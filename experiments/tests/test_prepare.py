import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.common import ROOT, code_hashes, configuration, identity, read_json, sha256, write_json
from training.data import load_prepared
from experiments.campaign import frozen
from experiments.prepare import prepare


class PreparationTests(unittest.TestCase):
    def test_freezes_shared_holdouts_and_independent_per_recipe_manifests(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = read_json(ROOT / "experiments/default_campaign.json")
            config.update(output=str(root / "output"), dataset=str(root / "dataset"), bench=str(root / "bench"),
                          legacy_experiment=str(root / "legacy"), validation_per_kind=2, knowledge_count=2,
                          flowgraph_count=2, agent_count=2)
            dataset, bench = Path(config["dataset"]), Path(config["bench"])
            def row(name, kind, split):
                return dict(id=name, kind=kind, split=split, group_id=name, input_ids=[1, 2],
                            labels=[-100, 2], targets=[], quality_lane="core")
            encoded = [row(f"q{i}", "qna", "validation") for i in range(8)]
            encoded += [row(f"t{i}", "trace", "validation") for i in range(3)]
            encoded += [row("train-q", "qna", "train"), row("train-t", "trace", "train")]
            meta = [dict(id=r["id"], group_id=r["id"], split=r["split"], question_id=r["id"] if r["kind"] == "qna" else None)
                    for r in encoded]
            questions = [dict(id=f"q{i}", question=f"Question {i}", task_type="reasoning") for i in range(8)]
            def jsonl(path, records):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(r)+"\n" for r in records))
            jsonl(dataset / "metadata/train.jsonl", [r for r in meta if r["split"] == "train"])
            jsonl(dataset / "metadata/validation.jsonl", [r for r in meta if r["split"] == "validation"])
            jsonl(dataset / "metadata/optional__recovery_train.jsonl", [])
            jsonl(dataset / "evaluation/questions_validation.jsonl", questions)
            jsonl(bench / "items/tier_k/dev/questions.jsonl", questions)
            jsonl(bench / "items/tier_k/dev/rubrics.jsonl",
                  [dict(question_id=q["id"], review=dict(status="approved")) for q in questions])
            for tier in ("f", "a"):
                for i in range(2):
                    write_json(bench / f"items/tier_{tier}/dev/task{i}/task.json",
                               dict(id=f"task{i}", split="dev", review=dict(status="approved")))
            write_json(Path(config["legacy_experiment"]) / "train/run.json",
                       dict(validation_ids=dict(qna=["q0"], trace=[]), training_ids=["train-q", "train-t"]))
            def encode(dataset_path, benchmark, output, profile, config_overrides, include_recovery):
                output.mkdir(parents=True)
                jsonl(output / "encoded.jsonl", encoded)
                write_json(output / "decisions.json", [])
                write_json(output / "evaluation.json", {})
                (output / "questions_dev.jsonl").write_text("")
                cfg = configuration(profile); cfg.update(config_overrides)
                manifest = dict(config=cfg, source={"metadata/train.jsonl": sha256(dataset / "metadata/train.jsonl")},
                                code=code_hashes(), benchmark={}, counts={},
                                artifacts={p.name: sha256(p) for p in output.iterdir() if p.is_file()})
                manifest["identity"] = identity(manifest)
                write_json(output / "manifest.json", manifest)
            with patch("experiments.prepare.benchmark_commit", return_value="benchmark"), \
                 patch("experiments.prepare.prepare_training", side_effect=encode) as encoder:
                prepare(config)
                prepare(config)
                self.assertEqual(encoder.call_count, 1)
            frozen(config)
            output = Path(config["output"])
            control = load_prepared(output / "runs/mixed_control/prepared")
            qna = load_prepared(output / "runs/qna_only/prepared")
            recovery = load_prepared(output / "runs/mixed_recovery/prepared")
            self.assertEqual(control["config"]["validation_ids"], qna["config"]["validation_ids"])
            self.assertEqual(qna["config"]["minimum_tool_conversations"], 0)
            self.assertFalse(control["config"]["include_recovery"])
            self.assertTrue(recovery["config"]["include_recovery"])
            self.assertNotEqual(control["identity"], qna["identity"])
            (output / "runs/qna_only/prepared/encoded.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                load_prepared(output / "runs/qna_only/prepared")


if __name__ == "__main__":
    unittest.main()
