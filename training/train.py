"""Train or resume one Nanbeige adapter using an approved preflight."""
import argparse
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
import time

import torch
from torch.utils.data import Dataset
from torch.utils.data import SequentialSampler
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

from training.common import identity, read_json, rows, sha256, write_json
from training.data import load_prepared
from training.model import Collator, load_training_model
from training.progress import Progress, ProgressCallback


class Conversations(Dataset):
    def __init__(self, examples, sequential=False):
        self.examples = examples
        self.sequential = sequential

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class BalancedTrainer(Trainer):
    def __init__(self, *args, progress=None, **kwargs):
        self.progress = progress
        super().__init__(*args, **kwargs)

    def _get_train_sampler(self):
        if getattr(self.train_dataset, "sequential", False):
            return SequentialSampler(self.train_dataset)
        return super()._get_train_sampler()

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        datasets = eval_dataset or self.eval_dataset
        metrics = {}
        for kind in datasets:
            if self.progress:
                batches = math.ceil(len(datasets[kind]) / self.args.eval_batch_size)
                self.progress.begin_validation(f"{metric_key_prefix}/{kind}", batches)
            metrics.update(super().evaluate(datasets[kind], ignore_keys=ignore_keys,
                                            metric_key_prefix=f"{metric_key_prefix}_{kind}"))
        metrics[f"{metric_key_prefix}_loss"] = sum(metrics[f"{metric_key_prefix}_{kind}_loss"]
                                                   for kind in datasets) / len(datasets)
        self.log({f"{metric_key_prefix}_loss": metrics[f"{metric_key_prefix}_loss"]})
        return metrics


def completed_checkpoint(path, run_identity):
    marker = Path(path) / "complete.json"
    if not marker.exists():
        return False
    record = read_json(marker)
    if record["run"] != run_identity:
        raise ValueError(f"Checkpoint belongs to another run: {path}")
    for name, digest in record["files"].items():
        if not (Path(path) / name).is_file() or sha256(Path(path) / name) != digest:
            return False
    return True


class DurableCheckpoints(TrainerCallback):
    def __init__(self, run_identity, progress=None, retain_steps=None):
        self.run_identity = run_identity
        self.progress = progress
        self.retain_steps = retain_steps

    def on_epoch_end(self, args, state, control, **kwargs):
        # A mid-epoch stop must retain the RNG state of the normal step checkpoint.
        # An extra evaluation here would consume RNG before overwriting that checkpoint.
        if state.epoch is not None and math.isclose(state.epoch, round(state.epoch), abs_tol=1e-6):
            control.should_evaluate = True
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        directory = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        files = {path.relative_to(directory).as_posix(): sha256(path)
                 for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "complete.json"}
        required = {"optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth", "adapter_model.safetensors"}
        if not required <= files.keys():
            raise RuntimeError(f"Checkpoint is incomplete: {required - files.keys()}")
        write_json(directory / "complete.json", {"run": self.run_identity, "files": files})
        if self.retain_steps is not None:
            keep = {directory.resolve()}
            if state.best_model_checkpoint:
                keep.add(Path(state.best_model_checkpoint).resolve())
            keep.update((Path(args.output_dir) / f"checkpoint-{step}").resolve() for step in self.retain_steps)
            for candidate in Path(args.output_dir).glob("checkpoint-*"):
                if (candidate.resolve().parent == Path(args.output_dir).resolve()
                        and candidate.resolve() not in keep and completed_checkpoint(candidate, self.run_identity)):
                    shutil.rmtree(candidate)
        if self.progress:
            self.progress.update("checkpoint saved", f"Completed and checksummed {directory.name}",
                                 checkpoint=str(directory), checkpoint_step=state.global_step)


class TrainingProgress(ProgressCallback, TrainerCallback):
    pass


class StageDeadline(TrainerCallback):
    """Save complete optimizer/RNG state at a safe step when a stage runs out of budget."""
    def __init__(self):
        self.deadline = time.monotonic() + float(os.environ.get("EXPERIMENT_STAGE_SECONDS", "inf"))
        if "EXPERIMENT_STAGE_DEADLINE" in os.environ:
            self.deadline = time.monotonic() + max(0, float(os.environ["EXPERIMENT_STAGE_DEADLINE"]) - time.time())

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == args.max_steps:
            control.should_save = True
            control.should_evaluate = True
        if time.monotonic() >= self.deadline:
            control.should_training_stop = True
            control.should_save = True
            control.should_evaluate = True
        return control


def train(prepared, preflight, output, resume=False, smoke_steps=0):
    progress = Progress(output)
    try:
        return _train(prepared, preflight, output, resume, smoke_steps, progress)
    except BaseException as error:
        progress.update("interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        f"{type(error).__name__}: {error}")
        raise


def _train(prepared, preflight, output, resume, smoke_steps, progress):
    prepared, output = Path(prepared), Path(output)
    progress.update("verifying inputs", "Checking prepared data, code hashes, environment and GPU")
    manifest = load_prepared(prepared)
    probe = read_json(preflight)
    if identity({key: value for key, value in probe.items() if key != "identity"}) != probe["identity"]:
        raise ValueError("Preflight identity mismatch")
    if not probe["passed"] or probe["experiment"] != manifest["identity"]:
        raise ValueError("A successful preflight for this exact experiment is required")
    if torch.cuda.get_device_name() != probe["gpu"]:
        raise ValueError("GPU changed. Run a new preflight before resuming.")
    if any(importlib.metadata.version(name) != version for name, version in probe["packages"].items()):
        raise ValueError("Training packages changed. Run a new preflight.")
    config = manifest["config"]
    set_seed(config["seed"])
    examples = [row for row in rows(prepared / "encoded.jsonl")
                if len(row["input_ids"]) <= probe["selected_context"]]
    progress.update("loading dataset", f"Loaded {len(examples)} conversations within {probe['selected_context']} tokens")
    training = [row for row in examples if row["split"] == "train"]
    if config.get("campaign"):
        from experiments.sampling import eligible_training
        training = eligible_training(examples, config)
    sampling_stats = None
    if config.get("campaign") and not smoke_steps:
        from experiments.sampling import schedule
        training, sampling_stats = schedule(examples, config)
    if smoke_steps:
        kinds = ("qna", "trace")
        if config.get("train_kind") in kinds:
            kinds = (config["train_kind"],)
        training = [min((row for row in training if row["kind"] == kind), key=lambda row: len(row["input_ids"]))
                    for kind in kinds]
    validation = {}
    for kind in ("qna", "trace"):
        selected = [row for row in examples if row["split"] == "validation" and row["kind"] == kind]
        if config.get("validation_ids"):
            selected = [row for row in selected if row["id"] in config["validation_ids"][kind]]
        selected.sort(key=lambda row: identity([config.get("data_seed", config["seed"]), row["id"]]))
        if not selected:
            raise ValueError(f"No {kind} validation conversations fit the selected context")
        validation[kind] = Conversations(selected[:2 if smoke_steps else config["validation_per_kind"]])
    run = dict(experiment=manifest["identity"], preflight=probe["identity"], config=config,
               context=probe["selected_context"], training_ids=[row["id"] for row in training],
               validation_ids={kind: [row["id"] for row in subset.examples] for kind, subset in validation.items()},
               smoke_steps=smoke_steps)
    if sampling_stats is not None:
        run["sampling"] = sampling_stats
    run["identity"] = identity(run)
    checkpoint = None
    if output.exists():
        if not resume or not (output / "run.json").exists() or read_json(output / "run.json") != run:
            raise ValueError("Output exists or run identity changed. Use a new output directory.")
        candidates = sorted(output.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]), reverse=True)
        checkpoint = next((path for path in candidates if completed_checkpoint(path, run["identity"])), None)
        if checkpoint is None:
            raise ValueError("No complete, verified checkpoint is available to resume")
        progress.update("resuming", f"Verified {checkpoint.name}", checkpoint=str(checkpoint),
                        checkpoint_step=int(checkpoint.name.split("-")[-1]))
    else:
        output.mkdir(parents=True)
        write_json(output / "run.json", run)
    tokenizer = AutoTokenizer.from_pretrained(prepared / "tokenizer")
    progress.update("loading model", "Loading the base model in NF4 and attaching LoRA adapters")
    model = load_training_model(config)
    progress.update("model loaded", f"GPU memory allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    arguments = TrainingArguments(
        output_dir=str(output), seed=config["seed"], data_seed=config["seed"],
        learning_rate=config["learning_rate"], num_train_epochs=config["epochs"],
        max_steps=smoke_steps if smoke_steps else config.get("max_steps", -1),
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation"],
        warmup_ratio=config["warmup_ratio"], max_grad_norm=config["max_grad_norm"],
        optim="adamw_bnb_8bit", fp16=True, bf16=False,
        eval_strategy="steps", eval_steps=config["checkpoint_steps"],
        save_strategy="steps", save_steps=config["checkpoint_steps"],
        save_total_limit=None if config.get("campaign") else 3,
        load_best_model_at_end=True, metric_for_best_model="loss", greater_is_better=False,
        logging_steps=1, report_to=[], prediction_loss_only=True, remove_unused_columns=False,
        dataloader_num_workers=0, save_safetensors=True, disable_tqdm=True)
    trainer = BalancedTrainer(model=model, args=arguments, tokenizer=tokenizer,
                              train_dataset=Conversations(training, sequential=bool(config.get("campaign")) and not smoke_steps),
                              eval_dataset=validation,
                              data_collator=Collator(tokenizer.pad_token_id),
                              callbacks=[TrainingProgress(progress), DurableCheckpoints(run["identity"], progress,
                                         config.get("retain_steps")), StageDeadline()],
                              progress=progress)
    started = time.monotonic()
    before = trainer.evaluate()
    smoke_validation = {kind: Conversations([row for row in training if row["kind"] == kind])
                        for kind in ("qna", "trace") if any(row["kind"] == kind for row in training)} if smoke_steps else None
    overfit_before = trainer.evaluate(smoke_validation) if smoke_steps else None
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    if config.get("max_steps") and not smoke_steps and trainer.state.global_step < config["max_steps"]:
        write_json(output / "interrupted.json", dict(step=trainer.state.global_step, reason="stage budget exhausted"))
        progress.update("interrupted", "Budget stop: checkpoint saved; resume this same run")
        return
    after = trainer.evaluate()
    overfit_after = trainer.evaluate(smoke_validation) if smoke_steps else None
    adapter = output / "adapter"
    progress.update("saving adapter", str(adapter))
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(adapter)
    write_json(output / "result.json", dict(run=run["identity"], before=before, after=after,
                                           best_checkpoint=trainer.state.best_model_checkpoint,
                                           global_step=trainer.state.global_step,
                                           smoke_training_loss_before=overfit_before,
                                           smoke_training_loss_after=overfit_after,
                                           smoke_passed=(overfit_after["eval_loss"] < overfit_before["eval_loss"]) if smoke_steps else None,
                                           elapsed_seconds=round(time.monotonic() - started, 2),
                                           peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30))
    result = read_json(output / "result.json")
    result["adapter_files"] = {path.relative_to(adapter).as_posix(): sha256(path)
                               for path in adapter.rglob("*") if path.is_file()}
    write_json(output / "result.json", result)
    print(f"Saved selected adapter: {adapter}", flush=True)
    if smoke_steps and overfit_after["eval_loss"] >= overfit_before["eval_loss"]:
        raise RuntimeError("The short training sample did not improve. Inspect the smoke result before the main run.")
    progress.update("completed", f"Saved selected adapter: {adapter}", adapter=str(adapter))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    train(args.prepared, args.preflight, args.output, args.resume, args.smoke_steps)
