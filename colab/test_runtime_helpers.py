import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import execution_colab


class SetupTests(unittest.TestCase):
    def test_runtime_overlay_keeps_frozen_files_and_reuses_verified_harness(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, experiment, output = (root / name for name in ("bundle", "experiment", "output"))
            bundle.mkdir()
            frozen_bytes = b"#!/bin/bash\r\nset -euo pipefail\r\n"
            with zipfile.ZipFile(bundle / "frozen-training.zip", "w") as archive:
                archive.writestr("code/serve/models.json", '{"llama_cpp":{"build":"b12020"}}')
                archive.writestr("code/serve/templates/nanbeige42.jinja", "original template")
                archive.writestr("code/serve/install_llamacpp.sh", frozen_bytes)
            (bundle / "grc-bench-colab.zip").write_bytes(b"verified fixture")
            (bundle / "BUNDLE.json").write_text('{"files":{}}')
            (bundle / "serving").mkdir()
            for name in ("pinned.sh", "install_llamacpp.sh", "run_local.sh"):
                (bundle / "serving" / name).write_bytes(b"#!/bin/bash\n")
            for required in ("prepared/manifest.json", "prepared/evaluation.json", "comparison/comparison.json",
                             "models/base-Q8_0.gguf", "models/sft-Q8_0.gguf"):
                path = experiment / required
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            host = root / "host"
            (host / "bench").mkdir(parents=True)
            (host / "bench/SNAPSHOT.json").write_text("snapshot")
            (host / "agent/.git").mkdir(parents=True)
            (host / "agent/.git/HEAD").write_text("6c9812884bebaa51991b91984cd5f1746003cc3d")
            (host / "agent/.venv/bin").mkdir(parents=True)
            (host / "agent/.venv/bin/python").write_text("fixture")
            source = f'''from pathlib import Path
PKG=Path("bench")
AGENT=Path("agent")
CACHE=Path("cache")
STAMP="fixture"
INNER_ENV={{}}
RESULT={{"steps":{{}}}}
DRIVE_OUT=None
def host(p): return Path({str(host)!r}) / p
def step(key, title, function): RESULT["steps"][key]={{"status":"ok"}}
def machine(): pass
def package(): pass
def namespaces(): pass
def gnuradio(): pass
def grc_agent(): pass
def llama(): pass
def pins(): pass
def episode_sandbox(): pass
'''
            (bundle / "grcbench_colab_steps.py").write_text(source)
            original_copy = shutil.copy2
            def copy(source, destination, **kwargs):
                if str(destination) == "/content/grc-bench-colab.zip":
                    return destination
                return original_copy(source, destination, **kwargs)
            with patch("execution_colab.shutil.copy2", side_effect=copy), \
                 patch("execution_colab.runtime_support.install", return_value={}) as install:
                first = execution_colab.setup(bundle, experiment, output)
                second = execution_colab.setup(bundle, experiment, output)
            self.assertEqual(install.call_count, 2)
            self.assertEqual(first["serving"], bundle / "serving")
            self.assertEqual(install.call_args.args[0], bundle / "serving")
            self.assertEqual((bundle / "frozen/code/serve/install_llamacpp.sh").read_bytes(), frozen_bytes)
            self.assertEqual((bundle / "serving/templates/nanbeige42.jinja").read_text(), "original template")
            self.assertTrue(second["RESULT"]["reused_verified_harness"])
            self.assertEqual(second["RESULT"]["steps"], {})


if __name__ == "__main__":
    unittest.main()
