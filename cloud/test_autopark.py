import argparse
import contextlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import autopark


class AutoParkTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(api_key="test-only", vm_id=123, name="vm", machine_id="local")
        self.instance = dict(id=123, name="vm", status="ACTIVE")

    def test_wrong_vm_never_validates(self):
        with patch.object(autopark, "machine_id", return_value="local"):
            for key, value in [("id", 999), ("name", "other"), ("status", "SHUTOFF")]:
                with self.assertRaises(RuntimeError):
                    autopark.validate_vm(self.record, dict(self.instance, **{key: value}))

    def test_wrong_machine_never_validates(self):
        with patch.object(autopark, "machine_id", return_value="other"):
            with self.assertRaises(RuntimeError):
                autopark.validate_vm(self.record, self.instance)

    def test_refuses_credential_redirect(self):
        with self.assertRaises(RuntimeError):
            autopark.NoRedirect().redirect_request(None, None, None, None, None, None)

    def test_refuses_symlink_output(self):
        root = Mock()
        root.is_dir.return_value = True
        root.is_symlink.return_value = True
        with patch.object(autopark, "Path", side_effect=lambda value: root):
            with self.assertRaises(RuntimeError):
                autopark.assert_persistent(["/checkpoint"])

    def test_no_mutating_api_when_storage_not_persistent(self):
        args = argparse.Namespace(session="test", rclone_config=Path("unused"))
        with patch.object(autopark, "check", return_value=(self.record, self.instance)), \
             patch.object(autopark, "assert_persistent", side_effect=RuntimeError("ephemeral")), \
             patch.object(autopark, "api") as api:
            with self.assertRaises(RuntimeError):
                autopark.finish(args)
            api.assert_not_called()

    def finish_case(self, exit_code):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(session="test", rclone_config=Path("unused"))
            home = Path(directory)
            (home / "sessions/test").mkdir(parents=True)
            process = Mock()
            process.wait.return_value = exit_code
            held = []

            @contextlib.contextmanager
            def exclusive(_):
                held.append(True)
                yield
                held.pop()

            def launch(*a, **kw):
                self.assertFalse(held, "Backup child must acquire its own runner lock")
                return process

            with patch.object(autopark.runner, "HOME", home), \
                 patch.object(autopark, "check", return_value=(self.record, self.instance)), \
                 patch.object(autopark, "assert_persistent"), \
                 patch.object(autopark.subprocess, "Popen", side_effect=launch), \
                 patch.object(autopark.runner, "exclusive", side_effect=exclusive), \
                 patch.object(autopark.os, "sync", create=True), \
                 patch.object(autopark.time, "sleep"), \
                 patch.object(autopark, "api") as api:
                autopark.finish(args)
                api.assert_called_once_with("test-only", "/123/hibernate?retain_ip=false")
            return autopark.runner.read(home / "sessions/test/hibernation.json"), process.wait.call_count

    def test_backup_then_hibernate(self):
        record, calls = self.finish_case(0)
        self.assertTrue(record["backup_verified"])
        self.assertEqual(calls, 1)

    def test_backup_failure_retries_then_preserves_root_by_hibernating(self):
        record, calls = self.finish_case(1)
        self.assertFalse(record["backup_verified"])
        self.assertEqual(calls, 3)

    def test_watch_uses_ubuntu_tmux_socket(self):
        args = argparse.Namespace(tmux_session="qoherent-smoke")
        with patch.object(autopark, "check"), patch.object(autopark.subprocess, "run") as run:
            run.return_value.returncode = 1
            autopark.watch(args)
            self.assertEqual(run.call_args.args[0][:4], ["runuser", "-u", "ubuntu", "--"])


if __name__ == "__main__":
    unittest.main()
