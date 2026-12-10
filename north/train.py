"""Native North attention-LoRA pilot with deterministic draws and durable step checkpoints."""
import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import random
import time

from north.common import ROOT, check_files, config, files, identity, read, rows, seal, verified, write


def train(output, mode):
    import torch
    from peft import PeftModel
    from transformers import get_linear_schedule_with_warmup, set_seed
    from north.model import batch, load, loss
    output = Path(output)
    cfg = config()
    environment = verified(output / "environment.json")
    if environment.get("runtime_policy") != {"hub_kernels": False}:
        raise ValueError("This North pilot requires the recorded native-PyTorch kernel policy")
    installed = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in importlib.metadata.distributions()}
    if installed != environment["packages"]:
        raise ValueError("Training environment changed since setup")
    prepared = verified(output / "prepared/manifest.json")
    check_files(output / "prepared", prepared["files"])
    directory = output / ("feasibility" if mode == "preflight" else "smoke" if mode == "smoke" else "train")
    record = seal(dict(prepared=prepared["identity"], mode=mode, config=cfg,
                       source_package=identity(read(ROOT / "PACKAGE.json")),
                       environment_sha256=verified(output / "environment.json")["identity"]))
    if (directory / "complete.json").exists():
        completed = verified(directory / "complete.json")
        if completed["run"] != record["identity"]:
            raise ValueError("Completed run identity changed")
        check_files(directory, completed["files"])
        return
    if mode == "pilot":
        verified(output / "checks-passed.json")
    set_seed(cfg["seed"])
    examples = rows(output / "prepared/encoded.jsonl")
    lookup = {r["id"]: r for r in examples}
    schedule = read(output / "prepared/schedule.json")
    validation = {k: [r for r in examples if r["split"] == "validation" and r["kind"] == k]
                  for k in ("qna", "trace")}
    train_rows = [lookup[i] for i in schedule]
    steps = cfg["max_steps"] if mode == "pilot" else 3 if mode == "smoke" else 1
    accumulation = cfg["gradient_accumulation"] if mode != "preflight" else 1
    model, coverage = load(cfg)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg["learning_rate"], weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, math.ceil(steps * cfg["warmup_ratio"])), steps)
    directory.mkdir(parents=True, exist_ok=True)
    run_path = directory / "run.json"
    if run_path.exists() and read(run_path) != record:
        raise ValueError("Partial run configuration changed")
    write(run_path, record)
    checkpoints = sorted(directory.glob("checkpoint-*/complete.json"),
                         key=lambda p: int(p.parent.name.split("-")[-1]), reverse=True)
    start = 0
    for marker in checkpoints:
        saved = verified(marker)
        if saved["run"] != record["identity"]:
            raise ValueError("Checkpoint identity mismatch")
        check_files(marker.parent, saved["files"])
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, load_file(str(marker.parent / "adapter/adapter_model.safetensors")))
        state = torch.load(marker.parent / "state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = saved["step"]
        break
    if not checkpoints and (directory / "started.json").exists():
        raise RuntimeError("Partial run has no verified checkpoint; inspect it rather than overwrite")
    write(directory / "started.json", dict(time_epoch=time.time()))

    def evaluate(short=False):
        model.eval()
        result = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for kind, subset in validation.items():
                subset = subset[:2] if short else subset
                values = [float(loss(model, batch(row))) for row in subset]
                if not all(math.isfinite(v) for v in values):
                    raise RuntimeError("Non-finite validation loss")
                result[kind] = sum(values) / len(values)
        model.train()
        return result

    before = evaluate(short=mode != "pilot") if start == 0 else read(directory / "before.json")
    write(directory / "before.json", before)
    begun = time.monotonic()
    for step in range(start, steps):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(accumulation):
            if mode == "preflight":
                row = max(train_rows, key=lambda r: len(r["input_ids"]))
                ids = (row["input_ids"] * math.ceil(cfg["context"] / len(row["input_ids"])))[:cfg["context"]]
                labels = (row["labels"] * math.ceil(cfg["context"] / len(row["labels"])))[:cfg["context"]]
                row = dict(input_ids=ids, labels=labels)
            elif mode == "smoke":
                kind = "qna" if micro % 2 == 0 else "trace"
                row = min((r for r in train_rows if r["kind"] == kind), key=lambda r: len(r["input_ids"]))
            else:
                row = train_rows[step * accumulation + micro]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                value = loss(model, batch(row))
            if not torch.isfinite(value):
                raise RuntimeError("Non-finite training loss")
            (value / accumulation).backward()
            losses.append(float(value.detach()))
        gradient = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["max_grad_norm"])
        if not torch.isfinite(gradient) or gradient <= 0:
            raise RuntimeError("Non-finite or zero adapter gradients")
        optimizer.step()
        scheduler.step()
        peak = torch.cuda.max_memory_reserved() / 2**30
        if peak > cfg["peak_reserved_gib"]:
            raise RuntimeError(f"Peak reserved {peak:.1f} GiB exceeds the declared memory allowance")
        print(json.dumps(dict(step=step + 1, steps=steps, loss=sum(losses)/len(losses),
                              peak_reserved_gib=peak, elapsed_seconds=time.monotonic()-begun)), flush=True)
        if (step + 1) % cfg["checkpoint_steps"] == 0 or step + 1 == steps:
            metrics = evaluate(short=mode != "pilot")
            checkpoint = directory / f"checkpoint-{step + 1}"
            if checkpoint.exists():
                raise RuntimeError("Incomplete checkpoint exists; inspect before retrying")
            checkpoint.mkdir()
            model.save_pretrained(checkpoint / "adapter")
            torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), checkpoint / "state.pt")
            write(checkpoint / "complete.json", seal(dict(run=record["identity"], step=step + 1,
                  validation=metrics, files=files(checkpoint))))
    after = evaluate(short=mode != "pilot")
    complete = [(verified(p), p.parent) for p in directory.glob("checkpoint-*/complete.json")]
    best_record, best_path = min(complete, key=lambda pair: (sum(pair[0]["validation"].values())/2, pair[0]["step"]))
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, load_file(str(best_path / "adapter/adapter_model.safetensors")))
    model.save_pretrained(directory / "adapter")
    # Verify the serialized attention adapter can be loaded back into this base.
    model.load_adapter(directory / "adapter", adapter_name="reload_check", is_trainable=False)
    model.delete_adapter("reload_check")
    result = dict(run=record["identity"], steps=steps, before=before, after=after, coverage=coverage,
                  selected_checkpoint=best_path.name, selected_validation=best_record["validation"],
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  seconds=time.monotonic()-begun, context=cfg["context"],
                  files={"adapter/" + k: v for k, v in files(directory / "adapter").items()})
    write(directory / "complete.json", seal(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("preflight", "smoke", "pilot"), required=True)
    args = parser.parse_args()
    train(args.output, args.mode)
