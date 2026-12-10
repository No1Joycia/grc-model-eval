"""Local control-flow checks; no GPU or GNU Radio result is implied."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.common import sha256, write_json
from execution_eval import evaluate


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.args = types.SimpleNamespace(code=root / "code", bench=root / "bench", prepared=root / "prepared",
                                          reference=root / "reference", output=root / "output", arm="base", tier="F",
                                          base_url="http://localhost/v1", limit=1)
        self.calls = []
        self.valid = True
        fixture = self.args.bench / "fixture.txt"
        fixture.parent.mkdir()
        fixture.write_text("pinned source")
        write_json(self.args.bench / "SNAPSHOT.json", dict(commit="pinned", files={"fixture.txt": sha256(fixture)}))
        self.manifest = dict(identity="experiment", config=dict(benchmark_commit="pinned"), benchmark={})
        self.selection = dict(F=["one", "two"], A=["agent-one"])
        write_json(self.args.prepared / "evaluation.json", self.selection)
        for tier, names in self.selection.items():
            for name in names:
                (self.args.bench / f"items/tier_{tier.lower()}/dev" / name).mkdir(parents=True)
        signature = dict(experiment="experiment", precision="Q8_0", server={"build": "b12020"},
                         thinking=False, temperature=0.6, knowledge_max_tokens=1536)
        write_json(self.args.reference / "comparison.json", signature)
        class Episode:
            def __init__(self, **values):
                self.__dict__.update(values)
            def to_dict(self):
                return {k: str(v) if isinstance(v, Path) else v for k, v in self.__dict__.items()}
            @classmethod
            def from_dict(cls, values):
                return cls(**values)
        def run(tasks, spec, run_root, **kwargs):
            self.calls.append(tasks[0].name)
            run_root.mkdir(parents=True)
            (run_root / "trace.json").write_text("{}")
            return [Episode(run_id=tasks[0].name, task_id=tasks[0].name, run_dir=run_root, valid=self.valid,
                            grade=dict(passed=True), tier_f=dict(grade=dict(passed=True)), tool_calls=[],
                            unknown_tool_calls=[], timing=dict(episode_seconds=1), cap_failure=False,
                            status="completed", end_reason="done", usage={})]
        modules = {}
        for name, values in {
            "grcbench.common.environment": dict(check_pins=lambda: None),
            "grcbench.common.paths": dict(WORK=root / "work"),
            "grcbench.tier_a.models": dict(openai_compatible=lambda *args: None),
            "grcbench.tier_a.runner": dict(EpisodeResult=Episode, run_tasks=run),
            "grcbench.tier_a.tier_f_mode": dict(run_tier_f_samples=run),
            "grcbench.e2e": dict(_funnel=lambda grades: {})}.items():
            module = types.ModuleType(name)
            module.__dict__.update(values)
            modules[name] = module
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch("training.data.load_prepared", return_value=self.manifest))
        self.enterContext(patch("training.evaluate.server_settings", return_value=signature["server"]))

    def test_smoke_then_full_reuses_saved_tasks_and_retains_artifacts(self):
        evaluate(self.args)
        self.assertEqual(self.calls, ["one"])
        self.assertFalse((self.args.output / "base/F.json").exists())
        self.args.limit = 0
        evaluate(self.args)
        self.assertEqual(self.calls, ["one", "two"])
        result = json.loads((self.args.output / "base/F.json").read_text())
        self.assertEqual((result["tasks"], result["passed"]), (2, 2))
        for episode in result["episodes"]:
            self.assertTrue((Path(episode["run_dir"]) / "trace.json").is_file())
        self.args.tier = "A"
        evaluate(self.args)
        self.assertEqual(self.calls[-1], "agent-one")

    def test_infrastructure_failure_is_archived_without_becoming_a_scored_result(self):
        self.valid = False
        with self.assertRaisesRegex(RuntimeError, "Infrastructure error"):
            evaluate(self.args)
        self.assertFalse((self.args.output / "base/F.progress.json").exists())
        self.assertTrue(list(self.args.output.rglob("trace.json")))

    def test_modified_snapshot_is_rejected_before_tasks(self):
        (self.args.bench / "fixture.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            evaluate(self.args)
        self.assertEqual(self.calls, [])

    def test_changed_server_settings_are_rejected(self):
        write_json(self.args.reference / "comparison.json", {})
        with self.assertRaisesRegex(ValueError, "Server settings differ"):
            evaluate(self.args)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
