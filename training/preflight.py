"""Measure supported contexts and verify real adapter gradients before training."""
import argparse
import collections
import importlib.metadata
from pathlib import Path
import platform
import time

import torch
from transformers import AutoTokenizer, set_seed

from training.common import identity, read_json, rows, write_json
from training.data import load_prepared
from training.model import Collator, load_training_model


def probe(prepared, output):
    import bitsandbytes as bnb
    prepared, output = Path(prepared), Path(output)
    manifest = load_prepared(prepared)
    config = manifest["config"]
    if output.exists():
        raise FileExistsError(f"Preflight already exists: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("Connect a CUDA Colab runtime, then run preflight again")
    if config.get("required_gpu", "").lower() not in torch.cuda.get_device_name().lower():
        raise RuntimeError(f"This profile requires {config['required_gpu']}; connected GPU is {torch.cuda.get_device_name()}")
    memory_budget = min(config["peak_memory_gib"],
                        torch.cuda.get_device_properties(0).total_memory / 2**30 - 1)
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(prepared / "tokenizer")
    collator = Collator(tokenizer.pad_token_id)
    examples = [row for row in rows(prepared / "encoded.jsonl") if row["split"] == "train"]
    if config.get("campaign"):
        from experiments.sampling import eligible_training
        examples = eligible_training(examples, config)
    decisions = read_json(prepared / "decisions.json")
    model = load_training_model(config)
    optimizer = bnb.optim.AdamW8bit([parameter for parameter in model.parameters() if parameter.requires_grad],
                                  lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda")
    probes = []
    for context in config["contexts"]:
        eligible = [row for row in examples if len(row["input_ids"]) <= context]
        tool_rows = [row for row in eligible if any(target["tool_calls"] for target in row["targets"])]
        if len(tool_rows) < config["minimum_tool_conversations"]:
            probes.append(dict(context=context, passed=False, reason="insufficient_tool_conversation_coverage",
                               tool_conversations=len(tool_rows)))
            continue
        longest = max(eligible, key=lambda row: len(row["input_ids"]))
        batch = {name: value.cuda() for name, value in collator([longest]).items()}
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        losses, norm = [], 0.0
        try:
            model.train()
            for _ in range(config["probe_steps"]):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradients = [parameter.grad for parameter in model.parameters()
                             if parameter.requires_grad and parameter.grad is not None]
                if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
                    raise ValueError("Missing or nonfinite adapter gradients")
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"]))
                if norm == 0:
                    raise ValueError("Adapter gradients are zero")
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            seconds = (time.monotonic() - started) / config["probe_steps"]
            probes.append(dict(context=context, passed=peak <= memory_budget,
                               peak_memory_gib=round(peak, 3), seconds_per_conversation=round(seconds, 3),
                               longest_conversation_tokens=len(longest["input_ids"]), losses=losses,
                               adapter_gradient_norm=norm, tool_conversations=len(tool_rows)))
        except torch.cuda.OutOfMemoryError:
            probes.append(dict(context=context, passed=False, reason="cuda_out_of_memory"))
            break
        finally:
            optimizer.zero_grad(set_to_none=True)
            del batch
            torch.cuda.empty_cache()
        print(probes[-1], flush=True)
    passed = [item for item in probes if item["passed"]]
    selected = max(passed, key=lambda item: item["context"]) if passed else None
    selected_context = selected["context"] if selected else None
    coverage = collections.Counter()
    excluded = []
    if selected:
        for decision in decisions:
            key = f"{decision['split']}/{decision['kind']}/{decision['source']}/{decision['family']}"
            if decision["length"] <= selected_context:
                coverage[key] += 1
            else:
                excluded.append(decision)
    packages = ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "tokenizers"]
    result = dict(experiment=manifest["identity"], passed=bool(selected), selected_context=selected_context,
                  probes=probes, coverage=dict(coverage), excluded_for_context=excluded,
                  python=platform.python_version(), gpu=torch.cuda.get_device_name(),
                  memory_budget_gib=round(memory_budget, 3),
                  packages={name: importlib.metadata.version(name) for name in packages},
                  cuda=torch.version.cuda)
    if selected:
        count = sum(row["split"] == "train" and row["length"] <= selected_context for row in decisions)
        result["estimated_training_hours_upper_bound"] = round(selected["seconds_per_conversation"] * count / 3600, 2)
    result["identity"] = identity(result)
    write_json(output, result)
    print(f"Preflight {'passed' if selected else 'failed'}: {output}", flush=True)
    if not selected:
        raise RuntimeError("No context met the memory and tool-coverage requirements. See the preflight report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    probe(args.prepared, args.output)
