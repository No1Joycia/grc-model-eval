from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from training.common import identity, read_json, sha256, write_json
from experiments.artifacts import export, model_record, write_handoff


class ArtifactTests(unittest.TestCase):
    def test_export_is_verified_resumable_and_rejects_a_changed_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = dict(output=str(root / "campaign"))
            recipe = Path(config["output"]) / "runs/mixed_control"
            write_json(recipe / "prepared/manifest.json", dict(identity="prepared"))
            write_json(recipe / "train/run.json", dict(identity="run"))
            write_json(recipe / "train/result.json", dict(run="run"))
            module = types.ModuleType("training.export")
            merges = []
            def merge(prepared, run, output, checkpoint):
                merges.append(checkpoint)
                output.mkdir(parents=True)
            module.export = merge
            def command(arguments, **kwargs):
                if str(arguments[1]).endswith("to_gguf.sh"):
                    destination = Path(arguments[3])
                    destination.mkdir(exist_ok=True)
                    for precision in ("BF16", "Q8_0"):
                        (destination / f"Nanbeige-{precision}.gguf").write_bytes(precision.encode())
            with patch.dict("sys.modules", {"training.export": module}), \
                 patch.dict("os.environ", {"EXPERIMENT_WORK": str(root / "scratch")}), \
                 patch("experiments.artifacts.shutil.disk_usage", return_value=types.SimpleNamespace(free=100*2**30)), \
                 patch("experiments.artifacts.subprocess.run", side_effect=command):
                export(config, "mixed_control")
                export(config, "mixed_control")
            self.assertEqual(merges, [None])
            record = model_record(config, "mixed_control")
            self.assertEqual(set(record["files"]), {"Nanbeige-Q8_0.gguf"})
            model = Path(config["output"]) / "models/mixed_control/Nanbeige-Q8_0.gguf"
            model.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                model_record(config, "mixed_control")

    def test_handoff_uses_the_existing_declared_sample_counts(self):
        from training.common import ROOT
        with tempfile.TemporaryDirectory() as temporary:
            bench = ROOT / "grc-bench" if (ROOT / "grc-bench").exists() else ROOT.parent / "grc-bench"
            config = dict(output=temporary, bench=str(bench))
            write_json(Path(temporary) / "final/recipe.json", dict(benchmark_commit="pinned"))
            record = dict(files={f"Nanbeige-{p}.gguf": "checksum" for p in ("BF16", "Q8_0", "Q5_K_M", "Q4_K_M")})
            write_handoff(config, record)
            handoff = read_json(Path(temporary) / "final/benchmark-handoff.json")
            self.assertEqual(handoff["declarations"]["nb-bf16-s1"]["tiers"]["K"]["n"], 5)
            self.assertEqual(handoff["declarations"]["nb-bf16-s1"]["tiers"]["A"]["k"], 4)
            self.assertIn("--samples 5", handoff["command_templates"]["nb-q8-final"]["F"])
            self.assertIn("--allow-test", handoff["command_templates"]["nb-bf16-s1"]["K"])
            self.assertNotIn("A", handoff["command_templates"]["nb-q5km-final"])


if __name__ == "__main__":
    unittest.main()
