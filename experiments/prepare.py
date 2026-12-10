"""Freeze shared validation/evaluation selections and per-recipe training inputs."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess

from training.common import configuration, identity, read_json, rows, sha256, write_json
from training.data import balanced_selection, prepare as prepare_training
from experiments.campaign import frozen, sources


def benchmark_commit(bench):
    bench = Path(bench)
    if (bench / "SNAPSHOT.json").is_file():
        snapshot = read_json(bench / "SNAPSHOT.json")
        for name, digest in snapshot["files"].items():
            if sha256(bench / name) != digest:
                raise ValueError(f"Benchmark snapshot changed: {name}")
        return snapshot["commit"]
    if subprocess.check_output(["git", "-C", str(bench), "status", "--porcelain"], text=True).strip():
        raise ValueError("Use a clean benchmark checkout or a verified source snapshot")
    return subprocess.check_output(["git", "-C", str(bench), "rev-parse", "HEAD"], text=True).strip()


def select(config, encoded, metadata, bench, legacy):
    validation = {}
    for kind in ("qna", "trace"):
        candidates = [r for r in encoded if r["split"] == "validation" and r["kind"] == kind
                      and len(r["input_ids"]) <= config["context"]]
        candidates.sort(key=lambda r: identity([config["data_seed"], r["id"]]))
        if len(candidates) < config["validation_per_kind"]:
            raise ValueError(f"Insufficient {kind} validation coverage at fixed context")
        validation[kind] = [r["id"] for r in candidates[:config["validation_per_kind"]]]
    id_to_meta = {r["id"]: r for r in metadata}
    blocked_ids = {r["id"] for r in encoded if r["split"] == "train"}
    blocked_ids.update(r for ids in validation.values() for r in ids)
    if legacy:
        blocked_ids.update(r for ids in legacy["validation_ids"].values() for r in ids)
        blocked_ids.update(legacy["training_ids"])
        unknown = blocked_ids - id_to_meta.keys()
        if unknown:
            raise ValueError(f"Cannot establish legacy question provenance: {sorted(unknown)[:3]}")
    blocked_groups = {id_to_meta[r]["group_id"] for r in blocked_ids}
    blocked_questions = {r.get("question_id") for r in metadata if r["group_id"] in blocked_groups}
    rubrics = {r["question_id"]: r for r in rows(bench / "items/tier_k/dev/rubrics.jsonl")}
    references = {r["id"]: r for r in rows(Path(config["dataset"]) / "evaluation/questions_validation.jsonl")}
    knowledge = [r for r in rows(bench / "items/tier_k/dev/questions.jsonl")
                 if r["id"] not in blocked_questions and r["id"] in references
                 and rubrics.get(r["id"], {}).get("review", {}).get("status") in ("approved", "approved-with-edits")
                 and r.get("review", {}).get("status") != "rejected"]
    chosen = balanced_selection(knowledge, config["knowledge_count"], config["data_seed"], ["task_type"])
    selection = {"K": [r["id"] for r in chosen]}
    for tier, count, keys in (("F", config["flowgraph_count"], ["family", "level"]),
                              ("A", config["agent_count"], ["category"])):
        candidates = [read_json(p) for p in sorted((bench / f"items/tier_{tier.lower()}/dev").glob("*/task.json"))]
        candidates = [r for r in candidates if r["split"] == "dev"
                      and r.get("review", {}).get("status") in ("approved", "approved-with-edits")]
        selection[tier] = [r["id"] for r in balanced_selection(candidates, count, config["data_seed"], keys)]
    return validation, selection, chosen


def prepare(config):
    output, dataset, bench = (Path(config[k]) for k in ("output", "dataset", "bench"))
    if (output / "campaign.json").exists():
        frozen(config)
        print("Verified existing frozen campaign; nothing overwritten")
        return
    commit = benchmark_commit(bench)
    legacy_path = Path(config["legacy_experiment"]) / "train/run.json"
    if not legacy_path.is_file():
        raise FileNotFoundError(f"Need the completed experiment's validation IDs: {legacy_path}")
    legacy = read_json(legacy_path)
    metadata = list(rows(dataset / "metadata/train.jsonl")) + list(rows(dataset / "metadata/validation.jsonl"))
    metadata += list(rows(dataset / "metadata/optional__recovery_train.jsonl"))
    train_groups = {r["group_id"] for r in metadata if r["split"] == "train"}
    val_groups = {r["group_id"] for r in metadata if r["split"] == "validation"}
    if train_groups & val_groups:
        raise ValueError("Training/validation group leakage")
    master = output / "shared/prepared"
    common = dict(campaign=True, contexts=[config["context"]], seed=config["training_seed"],
                  data_seed=config["data_seed"], benchmark_commit=commit, max_steps=config["max_steps"],
                  validation_per_kind=config["validation_per_kind"], retain_steps=[150, 300, config["max_steps"]])
    if not master.exists():
        prepare_training(dataset, bench, master, "a100", config_overrides=common, include_recovery=True)
    else:
        from training.data import load_prepared
        existing = load_prepared(master)
        if any(existing["config"].get(k) != v for k, v in common.items()):
            raise ValueError("Incomplete preparation belongs to different settings; use a new output folder")
    encoded = list(rows(master / "encoded.jsonl"))
    validation, selection, questions = select(config, encoded, metadata, bench, legacy)
    write_json(output / "shared/selection.json", selection)
    write_json(output / "shared/validation.json", validation)
    write_json(output / "shared/questions.json", questions)
    original = read_json(master / "manifest.json")
    for name, recipe in config["runs"].items():
        destination = output / "runs" / name / "prepared"
        if destination.exists():
            # Interrupted preparation may be retried only after its shared inputs
            # and source/config provenance have been checked above.
            existing = read_json(destination / "manifest.json")
            if existing["source"] != original["source"]:
                raise ValueError("Existing per-run source differs; use a new campaign")
        else:
            shutil.copytree(master, destination)
        manifest = read_json(destination / "manifest.json")
        cfg = manifest["config"]
        cfg.update(common)
        cfg.update(learning_rate=recipe["learning_rate"], rank=recipe["rank"], alpha=recipe["alpha"],
                   train_kind=recipe["kind"], include_recovery=recipe.get("include_recovery", False),
                   minimum_tool_conversations=0 if recipe["kind"] == "qna" else 100,
                   validation_ids=validation)
        cfg.pop("trace_fraction", None)
        if "trace_fraction" in recipe:
            cfg["trace_fraction"] = recipe["trace_fraction"]
        write_json(destination / "evaluation.json", selection)
        with (destination / "questions_dev.jsonl").open("w", encoding="utf-8") as handle:
            for question in questions:
                handle.write(json.dumps(question) + "\n")
        manifest["artifacts"].update({name: sha256(destination / name) for name in ("evaluation.json", "questions_dev.jsonl")})
        manifest["benchmark"] = {k: v for k, v in manifest["benchmark"].items() if not k.startswith("items/")}
        for tier in ("F", "A"):
            for task in selection[tier]:
                for path in (bench / f"items/tier_{tier.lower()}/dev" / task).rglob("*"):
                    if path.is_file():
                        manifest["benchmark"][path.relative_to(bench).as_posix()] = sha256(path)
        manifest.pop("identity", None)
        manifest["identity"] = identity(manifest)
        write_json(destination / "manifest.json", manifest)
    artifacts = {p.relative_to(output).as_posix(): sha256(p)
                 for p in sorted((output / "shared").rglob("*")) if p.is_file()}
    for path in (output / "runs").glob("*/prepared/manifest.json"):
        artifacts[path.relative_to(output).as_posix()] = sha256(path)
    record = dict(config=config, code=sources(), benchmark_commit=commit, artifacts=artifacts,
                  benchmark_snapshot_sha256=sha256(bench / "SNAPSHOT.json") if (bench / "SNAPSHOT.json").exists() else None,
                  legacy_run_sha256=sha256(legacy_path),
                  serving_config_sha256=sha256(Path(__file__).resolve().parents[1] / "serve/models.json"))
    record["identity"] = identity(record)
    write_json(output / "campaign.json", record)
    print(f"Frozen campaign: {output}; independent K={len(selection['K'])}, F={len(selection['F'])}, A={len(selection['A'])}")
