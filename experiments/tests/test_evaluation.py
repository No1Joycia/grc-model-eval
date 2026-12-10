import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from training.common import identity, read_json, write_json
from experiments.evaluation import execute


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = dict(output=str(self.root / "campaign"), runs=dict(mixed_control={}))
        self.bench = self.root / "bench"
        self.selection = dict(F=["f1", "f2"], A=["a1", "a2"], K=["q1", "q2"])
        write_json(Path(self.config["output"]) / "shared/selection.json", self.selection)
        for tier in ("F", "A"):
            for task in self.selection[tier]:
                (self.bench / f"items/tier_{tier.lower()}/dev" / task).mkdir(parents=True)
        self.calls, self.valid = [], True
        class Episode:
            def __init__(self, **values):
                self.__dict__.update(values)
            def to_dict(self):
                return {k: str(v) if isinstance(v, Path) else v for k, v in self.__dict__.items()}
            @classmethod
            def from_dict(cls, values):
                return cls(**values)
        def tasks(items, spec, run_root, **kwargs):
            task = items[0].name
            self.calls.append(task)
            run_root.mkdir(parents=True)
            (run_root / "trace.json").write_text("{}")
            return [Episode(run_id=task, task_id=task, run_dir=run_root, valid=self.valid,
                            grade=dict(passed=True), tier_f=dict(grade=dict(passed=True)), tool_calls=[],
                            unknown_tool_calls=[], timing=dict(episode_seconds=1), cap_failure=False,
                            status="completed", end_reason="done", usage={})]
        modules = {}
        for name, values in {
            "grcbench.common.environment": dict(check_pins=lambda: None),
            "grcbench.common.paths": dict(WORK=self.root / "work"),
            "grcbench.tier_a.models": dict(openai_compatible=lambda *args: None),
            "grcbench.tier_a.runner": dict(EpisodeResult=Episode, run_tasks=tasks),
            "grcbench.tier_a.tier_f_mode": dict(run_tier_f_samples=tasks),
            "grcbench.tier_k.run": dict(load_split=lambda split: [dict(id=q, question=q, rubric={}) for q in self.selection['K']],
                                        route_answer=lambda question, text, **kwargs: dict(route="rules", credit=1))}.items():
            module = types.ModuleType(name); module.__dict__.update(values); modules[name] = module
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch("experiments.evaluation.frozen", return_value=dict(
            identity="campaign", benchmark_commit="pinned", serving_config_sha256="serving")))
        self.enterContext(patch("experiments.evaluation.benchmark_commit", return_value="pinned"))
        self.enterContext(patch("experiments.evaluation.server_settings", return_value=dict(build="b12020", context=65536, slots=1)))
        def ask(url, *args):
            self.assertEqual(url, "http://localhost/v1")
            return dict(choices=[dict(message=dict(content="Answer"), finish_reason="stop")], usage={})
        self.ask = self.enterContext(patch("trial_eval.run_trial.ask", side_effect=ask))

    def run_eval(self, mode="pilot", digest="digest", seconds=100000):
        execute(self.config, "mixed_control", digest, "http://localhost/v1", mode, seconds, self.bench)

    def test_smoke_then_pilot_reuses_tasks_and_completes_knowledge(self):
        self.run_eval("smoke")
        self.assertEqual(self.calls, ["f1", "a1"])
        self.assertFalse((Path(self.config['output']) / "evaluation/mixed_control/complete.json").exists())
        self.run_eval()
        self.assertEqual(self.calls, ["f1", "a1", "f2", "a2"])
        self.assertEqual(self.ask.call_count, 2)
        destination = Path(self.config['output']) / "evaluation/mixed_control"
        self.assertTrue((destination / "complete.json").is_file())
        self.assertEqual(read_json(destination / "K.json")["questions"], 2)
        self.run_eval()
        self.assertEqual(self.ask.call_count, 2)

    def test_model_change_is_rejected_before_reusing_results(self):
        self.run_eval("smoke")
        with self.assertRaisesRegex(ValueError, "model/configuration changed"):
            self.run_eval(digest="different")

    def test_budget_stop_does_not_declare_completion(self):
        self.run_eval(seconds=100)
        self.assertEqual(self.calls, [])
        self.assertFalse((Path(self.config['output']) / "evaluation/mixed_control/F.json").exists())

    def test_infrastructure_error_is_archived_without_scoring(self):
        self.valid = False
        with self.assertRaisesRegex(RuntimeError, "Infrastructure error"):
            self.run_eval()
        destination = Path(self.config['output']) / "evaluation/mixed_control"
        self.assertTrue(list(destination.rglob("trace.json")))
        self.assertFalse((destination / "F.progress.json").exists())


if __name__ == "__main__":
    unittest.main()
