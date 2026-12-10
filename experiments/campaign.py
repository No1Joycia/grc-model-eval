"""Campaign identity, immutable inputs and an active-stage compute ledger."""
from contextlib import contextmanager
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time

from training.common import ROOT, code_hashes, identity, read_json, sha256, write_json


def sources():
    paths = sorted((ROOT / "experiments").glob("*.py"))
    paths += [ROOT / "serve/models.json", ROOT / "serve/run_local.sh", ROOT / "serve/pinned.sh",
              ROOT / "serve/install_llamacpp.sh", ROOT / "convert/to_gguf.sh", ROOT / "convert/setup.sh",
              ROOT / "trial_eval/run_trial.py"]
    paths += [ROOT / "serve/runtime.py"]
    return {**code_hashes(), **{p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}}


def load(path):
    path = Path(path).resolve()
    config = read_json(path)
    required = {"version", "name", "output", "dataset", "bench", "legacy_experiment", "runs", "initial_runs",
                "budget_hours", "data_seed", "training_seed", "max_steps", "context", "validation_per_kind",
                "knowledge_count", "flowgraph_count", "agent_count"}
    if set(config) != required or config["version"] != 1:
        raise ValueError("Unsupported or incomplete campaign configuration")
    if not math.isfinite(config["budget_hours"]) or config["budget_hours"] <= 0:
        raise ValueError("budget_hours must be finite and positive")
    for field in ("max_steps", "context", "validation_per_kind", "knowledge_count", "flowgraph_count", "agent_count"):
        if not isinstance(config[field], int) or config[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if config["context"] != 16384:
        raise ValueError("This campaign fixes training context at 16384; use a new campaign version to change it")
    for key in ("output", "dataset", "bench", "legacy_experiment"):
        value = Path(config[key]).expanduser()
        config[key] = str((path.parent / value).resolve() if not value.is_absolute() else value.resolve())
    if ("mixed_control" not in config["runs"] or "mixed_control" not in config["initial_runs"]
            or len(config["initial_runs"]) != len(set(config["initial_runs"]))
            or any(name not in config["runs"] for name in config["initial_runs"])):
        raise ValueError("A mixed_control and valid initial_runs are required")
    for name, run in config["runs"].items():
        if not name.replace("_", "").isalnum() or "__" in name or name in ("base", "current", "final"):
            raise ValueError(f"Invalid/reserved run name: {name}")
        allowed = {"kind", "learning_rate", "rank", "alpha", "trace_fraction", "include_recovery", "optional"}
        if set(run) - allowed or run.get("kind") not in ("mixed", "qna", "trace"):
            raise ValueError(f"Invalid recipe: {name}")
        if (not 0 < run["learning_rate"] <= 0.01
                or any(not isinstance(run.get(key), int) or isinstance(run[key], bool) or run[key] <= 0
                       for key in ("rank", "alpha"))):
            raise ValueError(f"Invalid training settings: {name}")
        if "trace_fraction" in run and (run["kind"] != "mixed" or not 0 < run["trace_fraction"] < 1):
            raise ValueError("A mixed recipe needs both categories")
    if config["runs"]["mixed_control"]["kind"] != "mixed":
        raise ValueError("mixed_control must use both data categories")
    return config


def frozen(config):
    path = Path(config["output"]) / "campaign.json"
    manifest = read_json(path)
    body = {k: v for k, v in manifest.items() if k != "identity"}
    if identity(body) != manifest["identity"] or manifest["config"] != config or manifest["code"] != sources():
        raise ValueError("Campaign configuration/code changed; restore it or create a new campaign")
    for name, digest in manifest["artifacts"].items():
        if sha256(Path(config["output"]) / name) != digest:
            raise ValueError(f"Frozen campaign artifact changed: {name}")
    snapshot = Path(config["bench"]) / "SNAPSHOT.json"
    if snapshot.exists() and sha256(snapshot) != manifest["benchmark_snapshot_sha256"]:
        raise ValueError("Frozen benchmark snapshot identity changed")
    return manifest


def spent_hours(config):
    path = Path(config["output"]) / "ledger.json"
    entries = read_json(path) if path.exists() else []
    return sum(row.get("seconds", row.get("reserved_seconds", 0)) for row in entries) / 3600


@contextmanager
def stage(config, label, estimate_hours):
    """Interrupted reservations are charged conservatively until reconciled."""
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "active-stage.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    path = output / "ledger.json"
    started = time.monotonic()
    entries = read_json(path) if path.exists() else []
    remaining = config["budget_hours"] - spent_hours(config)
    print(f"{label}: estimate {estimate_hours:.2f} h; remaining {remaining:.2f} h (active-stage estimate, not billing)", flush=True)
    index = None
    try:
        if estimate_hours > remaining:
            raise RuntimeError("Estimated stage exceeds remaining campaign budget; completed work is retained")
        index = len(entries)
        entries.append(dict(stage=label, started_utc=datetime.now(timezone.utc).isoformat(),
                            status="running", reserved_seconds=estimate_hours * 3600))
        write_json(path, entries)
        yield max(0, remaining * 3600)
    except BaseException:
        if index is not None:
            entries[index]["status"] = "interrupted"
        raise
    else:
        entries[index]["status"] = "finished"
    finally:
        if index is not None:
            entries[index]["seconds"] = round(time.monotonic() - started, 3)
            write_json(path, entries)
        lock.unlink(missing_ok=True)
