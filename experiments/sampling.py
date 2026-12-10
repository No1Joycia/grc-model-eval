"""Deterministic conversation budgets, independent of model/tokenizer packages."""
from collections import Counter
import random


def eligible_training(examples, config):
    kind = config.get("train_kind", "mixed")
    return [row for row in examples if row["split"] == "train"
            and len(row["input_ids"]) <= max(config["contexts"])
            and (kind == "mixed" or row["kind"] == kind)
            and (config.get("include_recovery", False) or row.get("quality_lane") != "recovery")]


def schedule(examples, config):
    """One fixed sequential epoch, exactly max_steps * accumulation draws."""
    pools = {}
    eligible = eligible_training(examples, config)
    if not eligible:
        raise ValueError("No eligible training conversations")
    rng = random.Random(config["seed"])
    count = config["max_steps"] * config["gradient_accumulation"]
    fraction = config.get("trace_fraction")
    if fraction is None:
        pools["all"] = sorted(eligible, key=lambda row: row["id"])
        kinds = ["all"] * count
    else:
        if not 0 <= fraction <= 1:
            raise ValueError("trace_fraction must be between zero and one")
        pools = {kind: sorted([row for row in eligible if row["kind"] == kind], key=lambda row: row["id"])
                 for kind in ("trace", "qna")}
        traces = round(count * fraction)
        kinds = ["trace"] * traces + ["qna"] * (count - traces)
        rng.shuffle(kinds)
    draws, positions = [], {}
    for kind in kinds:
        if not pools[kind]:
            raise ValueError(f"No eligible examples for {kind}")
        position = positions.get(kind, 0)
        if position % len(pools[kind]) == 0:
            rng.shuffle(pools[kind])
        draws.append(pools[kind][position % len(pools[kind])])
        positions[kind] = position + 1
    consumed = Counter(row["id"] for row in draws)
    stats = dict(conversation_draws=len(draws), unique_conversations=len(consumed),
                 effective_epochs=len(draws) / len(eligible),
                 input_tokens=sum(len(row["input_ids"]) for row in draws),
                 supervised_tokens=sum(sum(token != -100 for token in row["labels"][1:]) for row in draws),
                 draws_by_kind=dict(Counter(row["kind"] for row in draws)))
    return draws, stats
