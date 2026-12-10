"""Retokenize the frozen Nanbeige cohort; never select from benchmark test items."""
import copy
import json
from pathlib import Path
import shutil
import sys

from data.loader import iter_split
from north.common import ROOT, check_files, config, files, identity, read, rows, seal, sha, verified, write
from north.encode import encode


def prepare(output, bench):
    from transformers import AutoTokenizer
    output, bench = Path(output), Path(bench)
    cfg = config()
    cohort = read(ROOT / "north/cohort.json")
    snapshot = read(bench / "SNAPSHOT.json")
    if snapshot["commit"] != cfg["evaluation"]["benchmark_commit"]:
        raise ValueError("Wrong benchmark snapshot")
    check_files(bench, snapshot["files"])
    sys.path.insert(0, str(bench / "src"))
    from grcbench.common.canary import CANARY_GUID
    from grcbench.common.dev_preflight import validate
    from grcbench.common.tokens import truncate_tool_output
    validate(read(ROOT / "north/selection.json"), root=bench)
    path = output / "prepared"
    if path.exists():
        record = verified(path / "manifest.json")
        check_files(path, record["files"])
        if record["config"] != cfg:
            raise ValueError("Existing preparation belongs to different settings")
        return record
    frozen = ROOT / "frozen-prepared"
    if frozen.exists():
        record = verified(frozen / "manifest.json")
        check_files(frozen, record["files"])
        if (record["config"] != cfg or record["cohort_sha256"] != sha(ROOT / "north/cohort.json")
                or record["benchmark_snapshot_sha256"] != sha(bench / "SNAPSHOT.json")):
            raise ValueError("CPU-prepared inputs do not match this campaign")
        shutil.copytree(frozen, path)
        return record
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for assistant loss masking")
    template = tokenizer.chat_template
    if not isinstance(template, str) or identity(template) != read(ROOT / "north/upstream.json")["template_identity"]:
        raise ValueError("Native North template differs from the pinned source")
    dataset = ROOT / "dataset/qoherent_v3"
    blocked = {line.strip() for line in (bench / "handoff/training_team/exclude_question_ids.txt").read_text().splitlines()
               if line.strip() and not line.startswith("#")}
    blocked |= {r["id"] for r in rows(dataset / "evaluation/reserved_question_ids.jsonl")}
    desired = {"train": set(cohort["training_ids"]),
               "validation": set(sum(cohort["validation_ids"].values(), []))}
    kept, dropped, seen = [], [], {"train": set(), "validation": set()}
    groups = {"train": set(), "validation": set()}
    for split in desired:
        for original, meta in iter_split(dataset, split):
            if original["id"] not in desired[split]:
                continue
            seen[split].add(original["id"])
            if (meta["split"] != split or CANARY_GUID in json.dumps(original)
                    or (split == "train" and meta.get("question_id") in blocked)):
                raise ValueError("Held-out data/canary/split violation")
            groups[split].add(meta["group_id"])
            record = copy.deepcopy(original)
            for message in record["messages"]:
                if message["role"] == "tool":
                    message["content"] = truncate_tool_output(message["content"])
            encoded = encode(record, meta, tokenizer, template)
            if len(encoded["input_ids"]) > cfg["context"]:
                dropped.append(dict(id=encoded["id"], split=split, tokens=len(encoded["input_ids"])))
            else:
                kept.append(encoded)
    if seen != desired or groups["train"] & groups["validation"]:
        raise ValueError("Missing cohort records or training/validation group leakage")
    evaluation_groups = {m["group_id"] for _, m in iter_split(dataset, "validation")
                         if m.get("question_id") in read(ROOT / "north/selection.json")["K"]}
    if evaluation_groups & (groups["train"] | groups["validation"]):
        raise ValueError("Development knowledge questions overlap training/loss validation")
    for kind in ("qna", "trace"):
        if sum(r["split"] == "validation" and r["kind"] == kind for r in kept) < 32:
            raise ValueError("Fewer than 32 frozen validation examples fit; review cohort before training")
    if len([r for r in kept if r["split"] == "train"]) < .90 * len(desired["train"]):
        raise ValueError("More than 10% of the frozen training cohort exceeds North context")
    path.mkdir(parents=True)
    tokenizer.save_pretrained(path / "tokenizer")
    with (path / "encoded.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    training = {r["id"]: r for r in kept if r["split"] == "train"}
    # Preserve the existing conversation order. If North tokenizes a conversation
    # beyond 16K, remove the whole conversation and cycle the remaining order.
    order = [i for i in cohort["training_ids"] if i in training]
    draws = [order[i % len(order)] for i in range(cfg["max_steps"] * cfg["gradient_accumulation"])]
    write(path / "schedule.json", draws)
    write(path / "selection.json", read(ROOT / "north/selection.json"))
    write(path / "cohort-report.json", dict(dropped=dropped,
        original_draws=len(cohort["training_ids"]), retained_training=len(training),
        conversation_draws=len(draws), input_tokens=sum(len(training[i]["input_ids"]) for i in draws),
        supervised_tokens=sum(sum(t != -100 for t in training[i]["labels"][1:]) for i in draws),
        note="Same source cohort/order; native tokenizer can exclude whole overlength records. Attention-only LoRA."))
    record = seal(dict(config=cfg, cohort_sha256=sha(ROOT / "north/cohort.json"),
                       benchmark_snapshot_sha256=sha(bench / "SNAPSHOT.json"), files=files(path)))
    write(path / "manifest.json", record)
    return record
