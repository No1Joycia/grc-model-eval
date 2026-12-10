"""CPU regression tests against the actual frozen selection and derived package."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import evaluation_repair as repair


class RepairUnitTests(unittest.TestCase):
    def test_queue_cannot_retrain_or_export(self):
        self.assertEqual(len(repair.queue()), 7)
        self.assertEqual({row[0] for row in repair.queue()}, {"evaluate", "report"})
        self.assertEqual({row[1] for row in repair.queue() if row[0] == "evaluate"},
                         {"base", "current", "mixed_control", "mixed_gentle", "qna_only", "traces_only"})

    def test_metadata_copies_are_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            source, destination = Path(temp)/"ledger.json", Path(temp)/"other.json"
            source.write_text("original")
            repair.copy_artifact(source, destination)
            destination.write_text("changed")
            self.assertEqual(source.read_text(), "original")

    def test_unsafe_archive_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"bad.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("grc-bench-colab/../../outside", "bad")
            with self.assertRaises(ValueError):
                repair.extract_benchmark(path, Path(temp)/"target")


@unittest.skipUnless(os.environ.get("QOH_REPAIR_PACKAGE"), "Set QOH_REPAIR_PACKAGE to test the built artifact")
class RepairPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.package = zipfile.ZipFile(os.environ["QOH_REPAIR_PACKAGE"])
        cls.package.extractall(cls.root)
        cls.bench = repair.extract_benchmark(cls.root/"grc-bench-eval-repair-v1.zip", cls.root/"runtime")
        cls.selection = cls.root/"frozen-selection.json"

    @classmethod
    def tearDownClass(cls):
        cls.package.close()
        cls.temp.cleanup()

    def invoke(self):
        env = dict(os.environ, PYTHONPATH=str(self.bench/"src"), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-m", "grcbench.common.dev_preflight", "--selection", str(self.selection)],
                              env=env, capture_output=True, text=True)

    def test_all_36_frozen_items_pass(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["counts"], {"K":20,"F":10,"A":6})

    @unittest.skipIf(sys.platform == "win32", "POSIX executable permission")
    def test_extracted_benchmark_launcher_is_executable(self):
        self.assertTrue(os.access(self.bench/"gb", os.X_OK))

    def test_missing_decisions_fail_before_models(self):
        path = self.bench/"reviews/tier_f.jsonl"
        data = path.read_bytes()
        path.unlink()
        try:
            result = self.invoke()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing eligibility decisions", result.stderr)
        finally:
            path.write_bytes(data)

    def test_unsettled_replacement_is_still_refused(self):
        path = self.bench/"reviews/tier_f.jsonl"
        data = path.read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        path.write_text("\n".join(json.dumps(r) for r in rows if r["key"] != ["gbf-dev-47"]))
        try:
            result = self.invoke()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("RunRefused", result.stderr)
        finally:
            path.write_bytes(data)

    def test_rejected_selected_task_is_refused(self):
        path = self.bench/"reviews/tier_f.jsonl"
        data = path.read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        for row in rows:
            if row["key"] == ["gbf-dev-02"]:
                row["final"] = "reject"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        try:
            result = self.invoke()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not approved: gbf-dev-02", result.stderr)
        finally:
            path.write_bytes(data)

    def test_decisions_hold_only_dev_eligibility_metadata(self):
        for path in (self.bench/"reviews").glob("*.jsonl"):
            for row in map(json.loads, path.read_text().splitlines()):
                self.assertEqual(set(row), {"sheet","key","final","decided_by","route"})
                self.assertIn("-dev-", row["key"][0])

    def test_package_manifest_checksums(self):
        manifest = json.loads(self.package.read("REPAIR.json"))
        for name, expected in manifest["files"].items():
            import hashlib
            self.assertEqual(hashlib.sha256(self.package.read(name)).hexdigest(), expected)

    @unittest.skipUnless(os.environ.get("QOH_FROZEN_SOURCE"), "Set QOH_FROZEN_SOURCE for byte-preservation regression")
    def test_original_benchmark_runtime_bytes_are_unchanged(self):
        with zipfile.ZipFile(os.environ["QOH_FROZEN_SOURCE"]) as outer:
            with zipfile.ZipFile(io.BytesIO(outer.read("support/grc-bench-colab.zip"))) as old:
                for name in old.namelist():
                    if name.endswith(("SNAPSHOT.json", "VERSION.txt", "/")):
                        continue
                    relative = name.removeprefix("grc-bench-colab/")
                    self.assertEqual((self.bench/relative).read_bytes(), old.read(name), relative)


if __name__ == "__main__":
    unittest.main()
