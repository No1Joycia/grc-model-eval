"""Actual tiny-model optimizer/RNG checks in the pinned training environment."""
import importlib.util
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("peft"),
                     "Requires the installed training environment")
class TrainingIntegrationTests(unittest.TestCase):
    def test_sequential_campaign_sampler_resumes_the_same_optimizer_trajectory(self):
        from training.tests import test_resume
        from training.train import Conversations
        with patch.object(test_resume, "Conversations", side_effect=lambda rows: Conversations(rows, sequential=True)):
            case = test_resume.ResumeTests("test_saved_optimizer_rng_and_scheduler_match_continuous_training")
            result = unittest.TestResult()
            case.run(result)
        self.assertEqual(result.errors + result.failures, [])

    def test_milestones_latest_and_best_are_retained(self):
        from training.train import DurableCheckpoints, completed_checkpoint, StageDeadline
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            callback = DurableCheckpoints("run", retain_steps=[2, 4])
            for step in range(1, 6):
                checkpoint = root / f"checkpoint-{step}"
                checkpoint.mkdir()
                for name in ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth", "adapter_model.safetensors"):
                    (checkpoint / name).write_bytes(b"state")
                callback.on_save(types.SimpleNamespace(output_dir=temporary),
                                 types.SimpleNamespace(global_step=step, best_model_checkpoint=str(root / "checkpoint-4") if step >= 4 else None),
                                 types.SimpleNamespace())
            self.assertEqual({p.name for p in root.iterdir()}, {"checkpoint-2", "checkpoint-4", "checkpoint-5"})
            self.assertTrue(completed_checkpoint(root / "checkpoint-5", "run"))
        with patch.dict("os.environ", {"EXPERIMENT_STAGE_DEADLINE": "0"}):
            deadline = StageDeadline()
        control = types.SimpleNamespace(should_training_stop=False, should_save=False, should_evaluate=False)
        deadline.on_step_end(types.SimpleNamespace(max_steps=10), types.SimpleNamespace(global_step=3), control)
        self.assertTrue(control.should_training_stop and control.should_save and control.should_evaluate)


if __name__ == "__main__":
    unittest.main()
