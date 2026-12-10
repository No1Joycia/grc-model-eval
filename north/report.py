"""Summarize paired DEV results and create a blinded human Q&A worksheet."""
import csv
from pathlib import Path
import random

from north.common import config, read, seal, sha, verified, write


def report(output):
    output = Path(output)
    results, review = {}, []
    mapping = {}
    for label in ("base", "sft"):
        directory = output / "evaluation" / label
        completed = verified(directory / "complete.json")
        from north.common import check_files
        check_files(directory, completed["files"])
        values = {tier: read(directory / f"{tier}.json") for tier in ("K", "F", "A")}
        results[label] = dict(F=values["F"], A=values["A"],
            knowledge_questions=values["K"]["questions"],
            truncated=sum(a["finish_reason"] == "length" for a in values["K"]["answers"].values()))
        for qid, answer in values["K"]["answers"].items():
            key = sha(directory / "K.json")[:12] + "-" + qid
            mapping[key] = dict(label=label, question_id=qid, answer_sha256=answer["answer_sha256"])
            credit = answer["rule_credit"]
            review.append(dict(review_id=key, question=answer["question"], answer=answer["answer"],
                rubric=str(answer.get("rubric") or ""),
                correct="" if credit is None else int(credit == 1), notes=""))
    random.Random(42).shuffle(review)
    path = output / "review/blinded.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(review[0]))
            writer.writeheader()
            writer.writerows(review)
    write(output / "review/private-mapping.json", mapping)
    write(output / "comparison.json", seal(dict(results=results, config=config(),
        knowledge_status="Human grading required; loss is not accuracy",
        selection_status="Development pilot only; final checkpoint/benchmark decision requires review",
        comparability="North base vs North SFT matched; earlier Nanbeige short-budget/no-thinking scores are contextual")))
    text = ["North-Mini-Code development pilot", "", "Model | F passes | A passes | Q&A truncated"]
    for label, row in results.items():
        text.append(f"{label} | {row['F']['passed']}/{row['F']['tasks']} | {row['A']['passed']}/{row['A']['tasks']} | {row['truncated']}/20")
    text += ["", "Complete review/blinded.csv before choosing a final checkpoint.",
             "Inspect per-episode endings and valid edits, not just aggregate pass counts.",
             "No test-split runs or final training were launched."]
    (output / "RESULTS.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
