import tempfile
from pathlib import Path
import unittest

from experiments.harness import ready
from training.common import sha256, write_json


class HarnessReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = dict(output=str(self.root / "output"), bench=str(self.root / "bench"))
        self.rootfs = self.root / "rootfs"
        self.installed = self.rootfs / "root/grc-bench-colab/SNAPSHOT.json"
        self.expected = Path(self.config["bench"]) / "SNAPSHOT.json"
        for path in (self.installed, self.expected):
            write_json(path, dict(commit="campaign", files={}))
        self.agent = self.rootfs / "root/grc-agent"
        self.head = self.agent / ".git/HEAD"
        self.head.parent.mkdir(parents=True)
        self.head.write_text("6c9812884bebaa51991b91984cd5f1746003cc3d\n")
        python = self.agent / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.touch()
        write_json(Path(self.config["output"]) / "harness.json", dict(snapshot=sha256(self.expected)))

    def test_matching_installed_harness_is_reused(self):
        self.assertTrue(ready(self.config, self.rootfs))

    def test_other_notebook_replaced_installed_snapshot(self):
        write_json(self.installed, dict(commit="older-evaluation", files={}))
        self.assertFalse(ready(self.config, self.rootfs))

    def test_agent_revision_changed(self):
        self.head.write_text("another-revision\n")
        self.assertFalse(ready(self.config, self.rootfs))

    def test_missing_installed_snapshot(self):
        self.installed.unlink()
        self.assertFalse(ready(self.config, self.rootfs))
