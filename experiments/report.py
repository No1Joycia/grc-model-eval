"""Blinded correctness review and conservative development-only model selection."""
import csv
from pathlib import Path

from training.common import identity, read_json, sha256, write_json
from experiments.campaign import frozen, spent_hours


def collect(config):
    manifest = frozen(config)
    root = Path(config["output"])
    mapping = {}
    candidates = {}
    for directory in sorted((root / "evaluation").glob("*")):
        if not directory.is_dir() or not (directory / "identity.json").exists():
            continue
        record = read_json(directory / "identity.json")
        check = {k: v for k, v in record.items() if k != "identity"}
        if record["campaign"] != manifest["identity"] or identity(check) != record["identity"]:
            raise ValueError(f"Changed evaluation identity: {directory.name}")
        if record["selection"] != read_json(root / "shared/selection.json"):
            raise ValueError("Evaluation task selection differs from the campaign")
        result = dict(label=directory.name, model_sha256=record["model_sha256"], complete=False)
        result["verified_completion"] = False
        result["verified_screen"] = False
        completion_path = directory / "complete.json"
        if not completion_path.exists():
            completion_path = directory / "screen-complete.json"
        if completion_path.exists():
            completion = read_json(completion_path)
            if completion["identity"] != record["identity"]:
                raise ValueError("Completion marker belongs to a different evaluation")
            for filename, digest in completion["files"].items():
                if sha256(directory / filename) != digest:
                    raise ValueError(f"Completed evaluation changed: {directory.name}/{filename}")
            result["verified_completion"] = completion_path.name == "complete.json"
            result["verified_screen"] = True
        for tier in ("F", "A", "K"):
            path = directory / f"{tier}.json"
            if not path.exists() and tier in ("F", "A"):
                path = directory / f"{tier}.screen.json"
            if path.exists():
                data = read_json(path)
                if data["identity"] != record["identity"]:
                    raise ValueError(f"Result from another evaluation: {path}")
                result[tier] = data
        if "K" in result:
            for question_id, answer in result["K"]["answers"].items():
                review_id = identity([manifest["identity"], directory.name, question_id])[:20]
                if answer["answer_sha256"] != identity(answer["answer"]):
                    raise ValueError("Knowledge answer checksum changed")
                mapping[review_id] = dict(label=directory.name, **answer)
        result["matched_screen"] = {}
        for tier in ("F", "A"):
            if tier in result:
                grades = {row["task"]: row["grade"] for row in result[tier].get("episodes", [])}
                selected = record["selection"][tier][:2]
                if all(task in grades for task in selected):
                    result["matched_screen"][tier] = dict(tasks=len(selected), passed=sum(bool(grades[task].get("passed")) for task in selected))
        candidates[directory.name] = result
    return manifest, candidates, mapping


def review(config, mapping):
    root = Path(config["output"]) / "review"
    path = root / "blinded.csv"
    fields = ["review_id", "answer_sha256", "question", "answer", "rubric", "rule_credit", "correct", "notes"]
    import json
    existing = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                key = row["review_id"]
                if key in existing or key not in mapping:
                    raise ValueError("Duplicate or unknown blinded review ID")
                answer = mapping[key]
                if row["answer_sha256"] != answer["answer_sha256"] or row["answer"] != answer["answer"]:
                    raise ValueError("Review answer changed; edit only correct and notes")
                if row["correct"] not in ("", "0", "1"):
                    raise ValueError("Review correct must be blank, 0 or 1")
                existing[key] = row
    for key, answer in mapping.items():
        if key in existing:
            continue
        credit = answer.get("rule_credit")
        existing[key] = dict(review_id=key, answer_sha256=answer["answer_sha256"], question=answer["question"],
                             answer=answer["answer"], rubric=json.dumps(answer["rubric"], ensure_ascii=False),
                             rule_credit="" if credit is None else credit,
                             correct="" if credit is None else "1" if credit == 1 else "0", notes="")
    root.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in sorted(existing):
            writer.writerow(existing[key])
    partial.replace(path)
    return existing


def rank(candidates, recipes, knowledge_count, flowgraph_count, agent_count):
    """Agent success first; incomplete evidence never becomes a winner."""
    control = candidates.get("mixed_control")
    eligible = []
    for label, result in candidates.items():
        recipe = recipes.get(label.split("__")[0])
        result["eligible_recipe"] = recipe is not None and recipe["kind"] == "mixed"
        result["complete"] = (result.get("verified_completion", False) and all(tier in result for tier in ("F", "A", "K"))
                              and result["F"]["tasks"] == flowgraph_count
                              and result["A"]["tasks"] == agent_count
                              and result["K"]["questions"] == knowledge_count
                              and result.get("qa_graded") == knowledge_count)
        result["evaluation_level"] = "pilot" if result["complete"] else "incomplete"
        if not result["eligible_recipe"] and result.get("verified_screen") and all(tier in result for tier in ("F", "A", "K")):
            screened = (result["F"]["tasks"] >= min(2, flowgraph_count)
                        and result["A"]["tasks"] >= min(2, agent_count)
                        and result["K"]["questions"] == knowledge_count and result.get("qa_graded") == knowledge_count)
            if screened and not result["complete"]:
                result["complete"] = True
                result["evaluation_level"] = "screen"
        if result["eligible_recipe"]:
            eligible.append(label)
    if control is None or not control["complete"]:
        return None, "Mixed control evaluation or Q&A grading is incomplete"
    if any(not candidates[label]["complete"] for label in eligible):
        return None, "A mixed-data candidate has incomplete evaluation or human grading"
    passing = [label for label in eligible if candidates[label]["qa_correct"] >= control["qa_correct"] - 1
               and candidates[label]["F"]["passed"] >= control["F"]["passed"] - 1]
    passing.sort(key=lambda label: (-candidates[label]["A"]["passed"], -candidates[label]["F"]["passed"],
                                   -candidates[label]["qa_correct"], label != "mixed_control", label))
    return passing[0], "Development recommendation; final training and benchmark remain separate"


def report(config):
    manifest, candidates, mapping = collect(config)
    grades = review(config, mapping)
    for label in config["initial_runs"]:
        candidates.setdefault(label, dict(label=label, complete=False))
    for label in config["runs"]:
        if (Path(config["output"]) / "runs" / label / "train/result.json").exists():
            candidates.setdefault(label, dict(label=label, complete=False))
    for label, result in candidates.items():
        name = label.split("__")[0]
        path = Path(config["output"]) / "runs" / name / "train/run.json"
        if path.exists():
            result["training_sampling"] = read_json(path).get("sampling", {})
    for result in candidates.values():
        result["qa_graded"] = result["qa_correct"] = 0
    for key, answer in mapping.items():
        grade = grades[key]["correct"]
        if grade != "":
            candidates[answer["label"]]["qa_graded"] += 1
            candidates[answer["label"]]["qa_correct"] += int(grade)
    winner, reason = rank(candidates, config["runs"], config["knowledge_count"],
                          config["flowgraph_count"], config["agent_count"])
    if any(not candidates[label]["complete"] for label in config["initial_runs"]):
        winner, reason = None, "Initial experiment campaign has incomplete evaluation or grading"
    if (Path(config["output"]) / "active-stage.lock").exists():
        winner, reason = None, "An experiment stage is still running or requires interruption recovery"
    output = Path(config["output"])
    summary = dict(campaign=manifest["identity"], recommendation=winner, reason=reason,
                   active_stage_hours=round(spent_hours(config), 3), candidates=candidates,
                   review_sha256=sha256(output / "review/blinded.csv"))
    write_json(output / "comparison.json", summary)
    lines = ["# Nanbeige recipe development experiments", "",
             "Development results only. Single-category runs diagnose training effects and cannot be selected as the final recipe.", "",
             "| Candidate | Agent passes | Flowgraph passes | Q&A correct / graded | Status |",
             "|---|---:|---:|---:|---|"]
    for label, result in sorted(candidates.items()):
        def score(tier):
            return f"{result[tier]['passed']}/{result[tier]['tasks']}" if tier in result else "pending"
        lines.append(f"| {label} | {score('A')} | {score('F')} | {result['qa_correct']}/{result['qa_graded']} | "
                     f"{result['evaluation_level']} |")
    lines += ["", "Matched screening subset (same tasks for every candidate; use this to compare diagnostic arms):", "",
              "| Candidate | Agent screen | Flowgraph screen |", "|---|---:|---:|"]
    for label, result in sorted(candidates.items()):
        screen = result.get("matched_screen", {})
        if screen:
            def screen_score(tier):
                return f"{screen[tier]['passed']}/{screen[tier]['tasks']}" if tier in screen else "pending"
            lines.append(f"| {label} | {screen_score('A')} | {screen_score('F')} |")
    lines += ["", "Training exposure (equal optimizer steps do not imply equal token exposure):", "",
              "| Candidate | Draws | Unique conversations | Input tokens | Supervised tokens | Effective epochs |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, result in sorted(candidates.items()):
        sampling = result.get("training_sampling")
        if sampling:
            lines.append(f"| {label} | {sampling['conversation_draws']} | {sampling['unique_conversations']} | "
                         f"{sampling['input_tokens']} | {sampling['supervised_tokens']} | {sampling['effective_epochs']:.3f} |")
    lines += ["", f"Recommendation: **{winner or 'pending'}**. {reason}.", "",
              "Fill blank correct cells in review/blinded.csv using 1 (fully correct) or 0 (not fully correct). "
              "Review both the final answer and explanation against the rubric; do not use text similarity as correctness.", "",
              f"Recorded active-stage time: {summary['active_stage_hours']:.2f} hours; not a Colab billing measurement."]
    text = "\n".join(lines) + "\n"
    (output / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return summary
