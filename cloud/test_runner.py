import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import runner


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_money_limit_counts_idle_time_and_uses_lower_ceiling(self):
        record = dict(started_epoch=100, max_hours=70, resource_limit_usd=100, hourly_resource_usd=2)
        self.assertEqual(runner.rental_remaining(record, now=3700), 49 * 3600)
        self.assertLess(runner.rental_remaining(record, now=100 + 51 * 3600), 0)

    def test_hour_limit_is_independent_of_low_hourly_price(self):
        record = dict(started_epoch=0, max_hours=70, resource_limit_usd=100, hourly_resource_usd=1)
        self.assertEqual(runner.rental_remaining(record, now=3600), 69 * 3600)

    def test_session_name_cannot_escape_backup_directory(self):
        for name in ("../original", "a/b", "foo:bar", "", "a" * 65):
            with self.assertRaises(ValueError): runner.valid_session(name)
        self.assertEqual(runner.valid_session("nanbeige-hs-01"), "nanbeige-hs-01")

    def test_exact_stage_arguments_and_safety_boundaries(self):
        args = runner.stage_arguments("train", "qna_only", True)
        self.assertIn("--smoke", args)
        self.assertEqual(args[0], str(runner.TRAIN_PYTHON))
        for action, run, smoke, mode in (("prepare", None, False, None),
                ("train", None, False, None), ("export", "mixed_rank32", False, None),
                ("report", "base", False, None), ("export", "mixed_gentle", True, None),
                ("train", "traces_only", False, "smoke")):
            with self.assertRaises(ValueError): runner.stage_arguments(action, run, smoke, mode)

    def test_host_python_path_is_independent_of_training_python(self):
        env = runner.environment()
        self.assertEqual(env["PATH"].split(":")[0], str(runner.BOOT_PYTHON.parent))
        self.assertNotEqual(runner.BOOT_PYTHON.parent, runner.TRAIN_PYTHON.parent)

    def test_atomic_records(self):
        path = self.root / "session/record.json"
        runner.write(path, dict(value=1))
        self.assertEqual(runner.read(path), dict(value=1))
        self.assertFalse(path.with_name(path.name + ".partial").exists())

    def test_source_archive_rejects_wrong_bytes(self):
        archive = self.root / "wrong.zip"
        archive.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Wrong recipe ZIP"):
            runner.extract_source(archive, self.root / "destination")

    def fixture_zip(self, names):
        archive = self.root / "fixture.zip"
        with zipfile.ZipFile(archive, "w") as z:
            files = {}
            for name, data in names.items():
                z.writestr(name, data)
                import hashlib
                files[name] = hashlib.sha256(data).hexdigest()
            z.writestr("BUNDLE.json", json.dumps(dict(files=files)))
        return archive

    def test_source_archive_preserves_exact_files(self):
        archive = self.fixture_zip({"training/a.py": b"original", "serve/a.sh": b"#!/bin/bash\n"})
        with patch.object(runner, "SOURCE_SHA", runner.sha(archive)):
            runner.extract_source(archive, self.root / "target")
        self.assertEqual((self.root / "target/training/a.py").read_bytes(), b"original")

    def test_source_archive_rejects_traversal(self):
        archive = self.fixture_zip({"../outside": b"bad"})
        with patch.object(runner, "SOURCE_SHA", runner.sha(archive)):
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP"):
                runner.extract_source(archive, self.root / "target")

    def test_source_archive_rejects_crlf_shell(self):
        archive = self.fixture_zip({"serve/a.sh": b"#!/bin/bash\r\n"})
        with patch.object(runner, "SOURCE_SHA", runner.sha(archive)):
            with self.assertRaisesRegex(ValueError, "CRLF"):
                runner.extract_source(archive, self.root / "target")

    def test_backup_targets_new_session_and_checks_uploaded_bytes(self):
        campaign = self.root / "campaign"
        runner.write(campaign / "campaign.json", {})
        args = argparse.Namespace(session="test-01", remote="drive:")
        with patch.object(runner, "CAMPAIGN", campaign), patch.object(runner, "HOME", self.root), \
                patch.object(runner, "require_vm"), patch.object(runner, "rclone") as rclone:
            runner.backup(args)
        calls = [c.args[1:] for c in rclone.call_args_list]
        self.assertEqual(calls[0][0], "copy")
        self.assertIn("hyperstack-runs/test-01/campaign", calls[0][2])
        self.assertEqual(calls[1][0], "check")
        self.assertTrue(all(c[0] not in ("sync", "delete", "purge") for c in calls))
        self.assertTrue((self.root / "sessions/test-01/backup-ok.json").is_file())

    def test_failed_backup_has_no_success_acknowledgement(self):
        campaign = self.root / "campaign"
        runner.write(campaign / "campaign.json", {})
        args = argparse.Namespace(session="test-01", remote="drive:")
        runner.write(self.root / "sessions/test-01/backup-ok.json", dict(time_epoch=1))
        with patch.object(runner, "CAMPAIGN", campaign), patch.object(runner, "HOME", self.root), \
                patch.object(runner, "require_vm"), patch.object(runner, "rclone", side_effect=RuntimeError("offline")):
            with self.assertRaises(RuntimeError): runner.backup(args)
        self.assertFalse((self.root / "sessions/test-01/backup-ok.json").exists())

    def test_stage_refuses_partial_input_download(self):
        runner.write(self.root / "sessions/test/fetch-in-progress.json", {})
        with patch.object(runner, "HOME", self.root), patch.object(runner, "require_vm"):
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                runner.run_stage(argparse.Namespace(session="test"))

    def test_rclone_requires_explicit_credentials_file(self):
        args = argparse.Namespace(rclone_config=None, remote="drive:")
        with self.assertRaisesRegex(ValueError, "rclone-config"):
            runner.rclone(args, "lsd", "drive:grc-finetune")

    def test_plan_does_not_use_network_or_provision_resources(self):
        with patch("sys.argv", ["runner.py", "plan"]), patch.object(runner, "command") as command, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            runner.main()
        command.assert_not_called()
        self.assertIn("No cloud resource", output.getvalue())

    def test_overnight_has_only_missing_training_and_no_final_or_optional_stages(self):
        queue = runner.overnight_queue()
        training = [r for a, r, s, m in queue if a == "train" and not s]
        self.assertEqual(training, ["qna_only", "traces_only"])
        self.assertEqual(queue[-1], ("report", None, False, None))
        self.assertFalse(any(a == "finalize" or r == "final" for a, r, s, m in queue))

    def test_overnight_plan_needs_no_vm(self):
        with patch("sys.argv", ["runner.py", "overnight"]), patch.object(runner, "require_vm") as vm, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            runner.main()
        vm.assert_not_called()
        self.assertIn("Plan only", output.getvalue())

    def test_budget_pause_is_not_marked_complete(self):
        with patch.object(runner, "CAMPAIGN", self.root):
            self.assertFalse(runner.stage_complete("train", "qna_only", False, None))
            runner.write(self.root / "runs/qna_only/train/result.json", dict(global_step=150))
            self.assertFalse(runner.stage_complete("train", "qna_only", False, None))
            runner.write(self.root / "runs/qna_only/train/result.json", dict(global_step=307))
            self.assertTrue(runner.stage_complete("train", "qna_only", False, None))


if __name__ == "__main__":
    unittest.main()
