"""Freeze data selection and encode complete conversations with explicit labels."""
import argparse
import collections
import copy
import csv
import json
from pathlib import Path
import re
import sys
import tempfile

from data.loader import iter_split
from training.common import ROOT, code_hashes, configuration, identity, read_json, rows, sha256, write_json

ASSISTANT_BRANCH = '{%- elif message.get(\'role\', \'\') == "assistant" %}'
TOOL_BRANCH = '{%- elif message.get(\'role\', \'\') == "tool" %}'
HEADER = "<|im_start|>assistant\n"


def marked_template(template):
    if template.count(ASSISTANT_BRANCH) != 1 or template.count(TOOL_BRANCH) != 1:
        raise ValueError("The pinned template changed. Review the assistant-span instrumentation.")
    return template.replace(ASSISTANT_BRANCH, ASSISTANT_BRANCH + "{{- span_start(loop.index0) }}").replace(
        TOOL_BRANCH, "{{- span_end(loop.index0) }}" + TOOL_BRANCH)


def encode_conversation(record, metadata, tokenizer, template):
    """Offsets come from the full tokenization, never separately tokenized prefixes."""
    options = dict(tools=record["tools"], enable_thinking=False, preserve_thinking=False,
                   tool_call_format="xml", add_generation_prompt=False, tokenize=False)
    plain = tokenizer.apply_chat_template(record["messages"], chat_template=template, **options)
    marker = "\ue000" + identity(record) + "\ue001"
    if marker in plain:
        raise ValueError("Span marker collides with conversation text")
    annotated = tokenizer.apply_chat_template(
        record["messages"], chat_template=marked_template(template),
        span_start=lambda index: marker + "S" + str(index) + marker,
        span_end=lambda index: marker + "E" + str(index) + marker, **options)
    pattern = re.compile(re.escape(marker) + r"([SE])(\d+)" + re.escape(marker))
    parts, spans = [], []
    cursor = position = 0
    opened = None
    for match in pattern.finditer(annotated):
        part = annotated[cursor:match.start()]
        parts.append(part)
        position += len(part)
        tag, index = match.group(1), int(match.group(2))
        if tag == "S":
            if opened is not None:
                raise ValueError("Nested assistant span")
            opened = (index, position)
        else:
            if opened is None or opened[0] != index:
                raise ValueError("Unpaired assistant span")
            spans.append((index, opened[1], position))
            opened = None
        cursor = match.end()
    parts.append(annotated[cursor:])
    if opened is not None or "".join(parts) != plain:
        raise ValueError("Span instrumentation changed the rendered conversation")
    mask = metadata["assistant_loss_mask"]
    if len(mask) != len(record["messages"]):
        raise ValueError("Message mask length mismatch")
    expected = [i for i, message in enumerate(record["messages"]) if message["role"] == "assistant"]
    if [span[0] for span in spans] != expected:
        raise ValueError("Assistant span count mismatch")
    encoding = tokenizer(plain, add_special_tokens=False, return_offsets_mapping=True)
    labels = [-100] * len(encoding["input_ids"])
    targets = []
    for index, start, end in spans:
        if not plain[start:end].startswith(HEADER):
            raise ValueError("Unexpected assistant header")
        start += len(HEADER)
        positions = [i for i, (left, right) in enumerate(encoding["offset_mapping"])
                     if right > left and left >= start and right <= end]
        if mask[index]:
            if not positions:
                raise ValueError("Positive assistant message has no supervised tokens")
            for i in positions:
                labels[i] = encoding["input_ids"][i]
            targets.append({"message": index, "tokens": len(positions),
                            "tool_calls": len(record["messages"][index].get("tool_calls", []))})
    if not targets:
        raise ValueError("Conversation has no positive assistant targets")
    return dict(id=record["id"], kind=metadata["kind"], source=metadata["source_set"],
                family=metadata.get("task_family"), input_ids=encoding["input_ids"], labels=labels,
                targets=targets, group_id=metadata["group_id"],
                quality_lane=metadata.get("quality_lane", "core"))


def flagged_questions(bench):
    path = Path(bench) / "handoff/training_team/test_twins.tsv"
    with path.open(encoding="utf-8-sig") as handle:
        return {row["training_id"]: row["kind"]
                for row in csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")}


def balanced_selection(records, count, seed, keys):
    """Round-robin strata, with seeded hashes for stable membership and order."""
    groups = collections.defaultdict(list)
    for record in records:
        groups[tuple(str(record.get(key, "")) for key in keys)].append(record)
    for group in groups.values():
        group.sort(key=lambda row: identity([seed, row["id"]]))
    selected = []
    while len(selected) < count and groups:
        for key in sorted(list(groups)):
            selected.append(groups[key].pop(0))
            if not groups[key]:
                del groups[key]
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError(f"Requested {count} records but found {len(selected)}")
    return selected


def evaluation_selection(dataset, bench, seed):
    knowledge = list(rows(bench / "items/tier_k/dev/questions.jsonl"))
    references = {row["id"]: row for row in rows(dataset / "evaluation/questions_validation.jsonl")}
    selected = balanced_selection(knowledge, 20, seed, ["task_type"])
    question_rows = [references[row["id"]] for row in selected]
    selection = {"K": [row["id"] for row in selected]}
    for tier, count, keys in [("F", 10, ["family", "level"]), ("A", 6, ["category"])]:
        tasks = [read_json(path) for path in sorted((bench / f"items/tier_{tier.lower()}/dev").glob("*/task.json"))]
        selection[tier] = [row["id"] for row in balanced_selection(tasks, count, seed, keys)]
    return selection, question_rows


def prepare(dataset, bench, output, profile=None, config_overrides=None, selection_override=None,
            include_recovery=False):
    from transformers import AutoTokenizer
    dataset, bench, output = Path(dataset), Path(bench), Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new experiment directory. Already exists: {output}")
    destination = output
    config = configuration(profile)
    if config_overrides:
        config.update(config_overrides)
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["hf_repo"],
                                             revision=config["model"]["revision"], use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Offset-based loss masks require the pinned fast tokenizer")
    template_path = ROOT / "serve/templates/nanbeige42.jinja"
    template = template_path.read_text(encoding="utf-8")
    sys.path.insert(0, str(bench / "src"))
    from grcbench.common.canary import CANARY_GUID
    from grcbench.common.tokens import truncate_tool_output
    flags = flagged_questions(bench)
    reserved = {row["id"] for row in rows(dataset / "evaluation/reserved_question_ids.jsonl")}
    dev_ids = {line.strip() for line in (bench / "handoff/training_team/exclude_question_ids.txt").read_text(
        encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}
    sources = ["train.jsonl", "validation.jsonl", "metadata/train.jsonl", "metadata/validation.jsonl",
               "evaluation/questions_validation.jsonl", "evaluation/reserved_question_ids.jsonl"]
    hashes = {name: sha256(dataset / name) for name in sources}
    handoff = bench / "handoff/training_team"
    benchmark_hashes = {name: sha256(handoff / name) for name in ["test_twins.tsv", "exclude_question_ids.txt"]}
    benchmark_hashes["tokens.py"] = sha256(bench / "src/grcbench/common/tokens.py")
    selection, questions = evaluation_selection(dataset, bench, config["seed"])
    if selection_override is not None:
        selection = selection_override
        references = {row["id"]: row for row in rows(dataset / "evaluation/questions_validation.jsonl")}
        questions = [references[question_id] for question_id in selection["K"]]
    if include_recovery:
        sources += ["optional/recovery_train.jsonl", "metadata/optional__recovery_train.jsonl"]
        hashes.update({name: sha256(dataset / name) for name in sources[-2:]})
    benchmark_hashes["dev_questions"] = sha256(bench / "items/tier_k/dev/questions.jsonl")
    for tier in ("F", "A"):
        for task_id in selection[tier]:
            task = bench / f"items/tier_{tier.lower()}/dev" / task_id
            for path in sorted(task.rglob("*")):
                if path.is_file():
                    benchmark_hashes[path.relative_to(bench).as_posix()] = sha256(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    tokenizer.save_pretrained(output / "tokenizer")
    counts = collections.Counter()
    excluded, decisions = [], []
    with (output / "encoded.jsonl").open("w", encoding="utf-8", newline="\n") as encoded_file:
        for split in ("train", "validation"):
            for original, meta in iter_split(dataset, split, include_recovery=include_recovery and split == "train"):
                question_id = meta.get("question_id")
                reason = flags.get(question_id) if split == "train" else None
                if split == "train" and question_id in reserved | dev_ids:
                    raise ValueError(f"Held-out question in training: {question_id}")
                if CANARY_GUID in json.dumps(original, ensure_ascii=False):
                    raise ValueError(f"Benchmark canary in {split}: {original['id']}")
                if reason:
                    excluded.append(dict(id=original["id"], question_id=question_id, reason=reason))
                    continue
                record = copy.deepcopy(original)
                shortened = 0
                for message in record["messages"]:
                    if message["role"] == "tool":
                        text = truncate_tool_output(message["content"])
                        shortened += text != message["content"]
                        message["content"] = text
                encoded = encode_conversation(record, meta, tokenizer, template)
                if include_recovery and meta.get("source_export", "").startswith("optional/"):
                    encoded["quality_lane"] = "recovery"
                length = len(encoded["input_ids"])
                decision = dict(id=encoded["id"], split=split, kind=meta["kind"], source=meta["source_set"],
                                family=meta.get("task_family"), length=length, shortened_tool_outputs=shortened,
                                positive_tokens=sum(target["tokens"] for target in encoded["targets"]),
                                positive_tool_calls=sum(target["tool_calls"] for target in encoded["targets"]))
                decisions.append(decision)
                counts[f"{split}_{meta['kind']}"] += 1
                if length <= max(config["contexts"]):
                    encoded["split"] = split
                    encoded_file.write(json.dumps(encoded, ensure_ascii=False) + "\n")
                if len(decisions) % 100 == 0:
                    print(f"Encoded {len(decisions)} conversations", flush=True)
    write_json(output / "decisions.json", decisions)
    write_json(output / "evaluation.json", selection)
    with (output / "questions_dev.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in questions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    artifact_hashes = {name: sha256(output / name) for name in
                       ["encoded.jsonl", "decisions.json", "evaluation.json", "questions_dev.jsonl"]}
    artifact_hashes.update({path.relative_to(output).as_posix(): sha256(path)
                           for path in sorted((output / "tokenizer").rglob("*")) if path.is_file()})
    manifest = dict(config=config, code=code_hashes(), source=hashes, benchmark=benchmark_hashes,
                    counts=dict(counts), excluded_questions=excluded, artifacts=artifact_hashes,
                    context_policy="complete conversations after the fixed benchmark tool-output cap")
    manifest["identity"] = identity(manifest)
    write_json(output / "manifest.json", manifest)
    output.rename(destination)
    print(json.dumps({"prepared": str(destination), "counts": dict(counts), "excluded_questions": len(excluded)}, indent=2))


def load_prepared(prepared):
    prepared = Path(prepared)
    manifest = read_json(prepared / "manifest.json")
    contents = {key: value for key, value in manifest.items() if key != "identity"}
    if identity(contents) != manifest["identity"]:
        raise ValueError("Experiment manifest identity mismatch")
    if code_hashes() != manifest["code"]:
        raise ValueError("Training code changed. Prepare a new experiment before resuming.")
    for name, digest in manifest["artifacts"].items():
        if sha256(prepared / name) != digest:
            raise ValueError(f"Prepared artifact changed: {name}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--bench", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", choices=["a100"])
    args = parser.parse_args()
    prepare(args.dataset, args.bench, args.output, args.profile)
