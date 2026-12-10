import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from training.common import ROOT, identity, read_json, sha256, write_json
from experiments.campaign import load, stage, spent_hours
from experiments.sampling import eligible_training, schedule
from experiments.prepare import select
from experiments.report import rank, review
from experiments.run import main, finalize, budget_config


def example(name, kind, lane="core", split="train"):
    return dict(id=name, kind=kind, split=split, quality_lane=lane, group_id=name,
                input_ids=[1, 2, 3, 4], labels=[-100, -100, 3, 4], targets=[])


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [example("q1", "qna"), example("q2", "qna"), example("t1", "trace"),
                     example("recovery", "trace", "recovery"), example("held", "qna", split="validation")]
        self.config = dict(seed=42, max_steps=4, gradient_accumulation=8, contexts=[16384], train_kind="mixed")

    def test_schedule_is_exact_deterministic_and_excludes_heldout_and_recovery(self):
        first, stats = schedule(self.rows, self.config)
        second, _ = schedule(self.rows, self.config)
        self.assertEqual([r["id"] for r in first], [r["id"] for r in second])
        self.assertEqual(len(first), 32)
        self.assertEqual({r["id"] for r in first}, {"q1", "q2", "t1"})
        self.assertEqual(stats["supervised_tokens"], 64)
        self.assertEqual(stats["input_tokens"], 128)

    def test_single_category_and_weighted_mix(self):
        selected, _ = schedule(self.rows, {**self.config, "train_kind": "trace"})
        self.assertEqual({r["id"] for r in selected}, {"t1"})
        selected, stats = schedule(self.rows, {**self.config, "trace_fraction": 0.75, "include_recovery": True})
        self.assertEqual(stats["draws_by_kind"], {"trace": 24, "qna": 8})
        self.assertIn("recovery", {r["id"] for r in selected})

    def test_missing_category_and_oversize_fail(self):
        with self.assertRaisesRegex(ValueError, "No eligible"):
            schedule([example("q", "qna")], {**self.config, "train_kind": "trace"})
        row = example("long", "qna")
        row["input_ids"] = [1] * 16385
        self.assertEqual(eligible_training([row], self.config), [])


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = read_json(ROOT / "experiments/default_campaign.json")
        self.config.update(output=str(self.root / "output"), dataset=str(self.root / "dataset"),
                           bench=str(self.root / "bench"), legacy_experiment=str(self.root / "legacy"),
                           validation_per_kind=2, knowledge_count=2, flowgraph_count=2, agent_count=2)
        self.path = self.root / "settings.json"
        write_json(self.path, self.config)

    def test_plan_is_read_only_and_needs_no_gpu_packages(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(["plan", "--campaign", str(self.path)])
        self.assertIn("mixed_control", output.getvalue())
        self.assertFalse(Path(self.config["output"]).exists())

    def test_config_rejects_unsupported_or_reserved_recipes(self):
        invalid = {**self.config, "context": 8192}
        write_json(self.path, invalid)
        with self.assertRaises(ValueError):
            load(self.path)
        invalid = {**self.config, "runs": {**self.config["runs"], "../escape": self.config["runs"]["mixed_control"]}}
        write_json(self.path, invalid)
        with self.assertRaises(ValueError):
            load(self.path)

    def test_stage_budget_lock_and_failure_accounting(self):
        config = {**self.config, "budget_hours": 0.1}
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            with stage(config, "too long", 1):
                self.fail("Must not start")
        with self.assertRaisesRegex(ValueError, "stopped"):
            with stage(config, "interrupted", 0.01):
                self.assertTrue((Path(config["output"]) / "active-stage.lock").exists())
                raise ValueError("stopped")
        self.assertFalse((Path(config["output"]) / "active-stage.lock").exists())
        entries = read_json(Path(config["output"]) / "ledger.json")
        self.assertEqual(entries[0]["status"], "interrupted")
        self.assertGreaterEqual(spent_hours(config), 0)

    def test_selection_excludes_loss_validation_legacy_and_rejected_tasks(self):
        dataset, bench = Path(self.config["dataset"]), Path(self.config["bench"])
        encoded = [example("v"+str(i), "qna", split="validation") for i in range(8)]
        encoded += [example("t"+str(i), "trace", split="validation") for i in range(3)]
        metadata = [dict(id=r["id"], group_id=r["group_id"], question_id="q"+r["id"][1:] if r["kind"] == "qna" else None)
                    for r in encoded]
        questions = [dict(id="q"+str(i), question="Question "+str(i), task_type="reasoning") for i in range(8)]
        for path, records in [(dataset / "evaluation/questions_validation.jsonl", questions),
                              (bench / "items/tier_k/dev/questions.jsonl", questions),
                              (bench / "items/tier_k/dev/rubrics.jsonl", [dict(question_id=q["id"], review=dict(status="approved")) for q in questions])]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r)+"\n" for r in records))
        for tier in ("f", "a"):
            for i in range(3):
                write_json(bench / f"items/tier_{tier}/dev/task{i}/task.json",
                           dict(id=f"task{i}", split="dev", review=dict(status="rejected" if i == 2 else "approved")))
        legacy = dict(validation_ids=dict(qna=["v0"], trace=[]), training_ids=[])
        validation, selection, _ = select(self.config, encoded, metadata, bench, legacy)
        self.assertNotIn("q0", selection["K"])
        self.assertFalse({"q"+r[1:] for r in validation["qna"]} & set(selection["K"]))
        self.assertEqual(set(selection["F"]), {"task0", "task1"})
        self.assertNotIn("task2", selection["A"])
        self.config["knowledge_count"] = 8
        with self.assertRaisesRegex(ValueError, "Requested"):
            select(self.config, encoded, metadata, bench, legacy)

    def test_finalize_freezes_fresh_mixed_training_and_is_idempotent(self):
        root = Path(self.config["output"])
        source = root / "runs/mixed_control/prepared"
        write_json(source / "manifest.json", dict(config=dict(max_steps=307), identity="old"))
        write_json(root / "runs/mixed_control/train/result.json", dict(best_checkpoint="checkpoint-300"))
        write_json(root / "comparison.json", dict(recommendation="mixed_control"))
        with patch("experiments.report.report", return_value=dict(recommendation="mixed_control")), \
             patch("experiments.run.frozen", return_value=dict(identity="campaign", benchmark_commit="bench")), \
             patch("experiments.run.model_record", return_value=dict(identity="artifact")):
            finalize(self.config, 6)
            finalize(self.config, 6)
        self.assertEqual(read_json(root / "final/prepared/manifest.json")["config"]["max_steps"], 300)
        self.assertEqual(read_json(root / "final/recipe.json")["policy"],
                         "fresh original base; both training categories; unchanged validation/test boundaries")
        self.assertEqual(budget_config(self.config, "final")["budget_hours"], 6)
        (root / "final/prepared/manifest.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "final training inputs changed"):
            budget_config(self.config, "final")


def candidate(agent=3, flow=5, qa=15, complete=True):
    return dict(verified_completion=complete, A=dict(passed=agent, tasks=6), F=dict(passed=flow, tasks=10),
                K=dict(questions=20), qa_correct=qa, qa_graded=20 if complete else 19)


class RankingTests(unittest.TestCase):
    def test_guardrails_and_diagnostic_exclusion(self):
        recipes = {name: dict(kind="mixed" if name != "traces_only" else "trace")
                   for name in ("mixed_control", "mixed_gentle", "traces_only")}
        candidates = dict(mixed_control=candidate(), mixed_gentle=candidate(agent=5, qa=13),
                          traces_only=candidate(agent=6))
        self.assertEqual(rank(candidates, recipes, 20, 10, 6)[0], "mixed_control")
        candidates["mixed_gentle"]["qa_correct"] = 14
        self.assertEqual(rank(candidates, recipes, 20, 10, 6)[0], "mixed_gentle")

    def test_ties_keep_control_and_incomplete_grading_blocks_winner(self):
        recipes = dict(mixed_control=dict(kind="mixed"), mixed_gentle=dict(kind="mixed"))
        candidates = dict(mixed_control=candidate(), mixed_gentle=candidate())
        self.assertEqual(rank(candidates, recipes, 20, 10, 6)[0], "mixed_control")
        candidates["mixed_gentle"]["qa_graded"] = 19
        self.assertIsNone(rank(candidates, recipes, 20, 10, 6)[0])

    def test_blinded_review_preserves_grades_and_rejects_changed_answers(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output=temporary)
            mapping = {"blind-id": dict(answer="Answer", answer_sha256=identity("Answer"), question="Question",
                                        rubric={}, rule_credit=None, label="mixed_control", question_id="q")}
            self.assertEqual(review(config, mapping)["blind-id"]["correct"], "")
            path = Path(temporary) / "review/blinded.csv"
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                fields, records = reader.fieldnames, list(reader)
            records[0]["correct"] = "1"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader(); writer.writerows(records)
            self.assertEqual(review(config, mapping)["blind-id"]["correct"], "1")
            mapping["blind-id"]["answer"] = "Changed"
            with self.assertRaisesRegex(ValueError, "changed"):
                review(config, mapping)


if __name__ == "__main__":
    unittest.main()
