"""Exercise notebook streaming, durable status, errors and resumed progress."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

from training.progress import Progress
from training.runtime import status_html, stream_command


class ProgressTests(unittest.TestCase):
    def test_resume_eta_uses_only_current_session_steps(self):
        now = [100.0]
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            progress = Progress(Path(temporary) / "train", clock=lambda: now[0])
            state = types.SimpleNamespace(global_step=25, max_steps=100, epoch=0.25)
            progress.begin_training(state)
            self.assertIsNone(progress.state["eta_seconds"])
            now[0] += 20
            state.global_step = 27
            state.epoch = 0.27
            progress.step(state)
            saved = json.loads(progress.path.read_text())
            self.assertEqual(saved["step"], 27)
            self.assertEqual(saved["percent"], 27)
            self.assertEqual(saved["eta_seconds"], 730)
            self.assertFalse((Path(temporary) / "train").exists())

    def test_notebook_streams_stdout_stderr_and_records_exit_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = io.StringIO()
            path = Path(temporary) / "log.txt"
            with contextlib.redirect_stdout(output):
                with self.assertRaises(subprocess.CalledProcessError):
                    stream_command([sys.executable, "-c", "import sys; print('visible output'); "
                                    "print('visible error', file=sys.stderr); sys.exit(7)"], path)
            self.assertIn("visible output", output.getvalue())
            self.assertIn("visible error", output.getvalue())
            self.assertIn("exited with code 7", path.read_text())

    def test_quiet_process_reports_heartbeat_and_updates_card(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = io.StringIO()
            ticks = []
            with contextlib.redirect_stdout(output):
                stream_command([sys.executable, "-c", "import time; time.sleep(1.2)"],
                               Path(temporary) / "quiet.log", heartbeat=0.1,
                               on_tick=lambda: ticks.append(True))
            self.assertIn("heartbeat", output.getvalue())
            self.assertTrue(ticks)

    def test_status_card_escapes_messages_and_shows_saved_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            progress = Progress(Path(temporary) / "train")
            progress.update("loading model", "<script>bad</script>", checkpoint="checkpoint-25")
            card = status_html(temporary, "train")
            self.assertNotIn("<script>", card)
            self.assertIn("&lt;script&gt;", card)
            self.assertIn("checkpoint-25", card)


if __name__ == "__main__":
    unittest.main()
