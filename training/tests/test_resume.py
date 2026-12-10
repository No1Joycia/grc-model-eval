"""Exercise the actual trainer callback and a resumed optimizer/scheduler trajectory."""
from pathlib import Path
import tempfile
import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel, TrainerCallback, TrainingArguments, set_seed

from training.model import Collator
from training.train import BalancedTrainer, Conversations, DurableCheckpoints, TrainingProgress, completed_checkpoint
from training.progress import Progress


class StopAfterCheckpoint(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 2:
            control.should_training_stop = True
        return control


class ResumeTests(unittest.TestCase):
    def test_saved_optimizer_rng_and_scheduler_match_continuous_training(self):
        torch.set_num_threads(1)
        examples = [dict(input_ids=[1, 3 + i, 5, 6, 7, 8], labels=[-100, -100, 5, 6, 7, 8]) for i in range(8)]
        validation = {kind: Conversations(examples[:2]) for kind in ("qna", "trace")}

        def trainer(directory, stop=False):
            set_seed(42)
            model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=1,
                                              n_head=2, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0))
            model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                                                    lora_dropout=0.1, target_modules=["c_attn"]))
            args = TrainingArguments(output_dir=str(directory), use_cpu=True, max_steps=4,
                                     per_device_train_batch_size=1, per_device_eval_batch_size=1,
                                     gradient_accumulation_steps=2, learning_rate=0.001,
                                     eval_strategy="steps", eval_steps=2, save_steps=2,
                                     save_strategy="steps", logging_strategy="no", report_to=[],
                                     disable_tqdm=True, remove_unused_columns=False,
                                     seed=42, data_seed=42, prediction_loss_only=True)
            progress = Progress(directory)
            callbacks = [TrainingProgress(progress), DurableCheckpoints("resume-regression", progress)]
            if stop:
                callbacks.append(StopAfterCheckpoint())
            return BalancedTrainer(model=model, args=args, train_dataset=Conversations(examples),
                                   eval_dataset=validation, data_collator=Collator(0), callbacks=callbacks,
                                   progress=progress)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            continuous = trainer(root / "continuous")
            continuous.evaluate()
            continuous.train()
            first = trainer(root / "resumed", stop=True)
            first.evaluate()
            first.train()
            checkpoint = root / "resumed/checkpoint-2"
            self.assertTrue(completed_checkpoint(checkpoint, "resume-regression"))
            resumed = trainer(root / "resumed")
            resumed.evaluate()
            resumed.train(resume_from_checkpoint=str(checkpoint))
            for (name, expected), (other_name, got) in zip(continuous.model.named_parameters(), resumed.model.named_parameters()):
                self.assertEqual(name, other_name)
                torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-8)
            self.assertEqual(continuous.state.global_step, resumed.state.global_step)


if __name__ == "__main__":
    unittest.main()
