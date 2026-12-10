"""DEV only: frozen GRC harness, native North format, matched base/SFT settings."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time
import urllib.request
import uuid

from north.common import ROOT, check_files, config, identity, read, seal, sha, verified, write


def evaluate(output, label, base_url, mode):
    from grcbench.common.environment import check_pins
    from grcbench.common.paths import REPO, WORK
    from grcbench.common.dev_preflight import validate
    from grcbench.tier_a.models import openai_compatible
    from grcbench.tier_a.runner import run_tasks
    from grcbench.tier_a.tier_f_mode import run_tier_f_samples
    from grcbench.tier_k.run import load_split, route_answer
    from grcbench.tier_k import answer_prompt
    cfg = config()
    output = Path(output)
    prepared = verified(output / "prepared/manifest.json")
    check_files(output / "prepared", prepared["files"])
    snapshot = read(REPO / "SNAPSHOT.json")
    if (sha(REPO / "SNAPSHOT.json") != prepared["benchmark_snapshot_sha256"]
            or snapshot["commit"] != cfg["evaluation"]["benchmark_commit"]):
        raise ValueError("Installed benchmark differs from the prepared experiment")
    check_files(REPO, snapshot["files"])
    selection = read(output / "prepared/selection.json")
    validate(selection)
    check_pins()
    artifact = verified(output / "models" / label / "artifact.json")
    check_files(output / "models" / label, artifact["files"])
    with urllib.request.urlopen(base_url.removesuffix("/v1") + "/props", timeout=30) as response:
        props = json.load(response)
    generation = props.get("default_generation_settings", {})
    if (not str(props.get("build_info", "")).startswith("b12020-")
            or generation.get("n_ctx") != 65536 or props.get("total_slots") != 1):
        raise ValueError("Server build/context/slots differ from the declared comparison")
    serving = dict(settings=cfg["evaluation"], build=props["build_info"],
                   params=generation.get("params"), template_sha256=sha(ROOT / "north/chat_template.jinja"),
                   knowledge_prompt=answer_prompt.snapshot())
    shared = output / "evaluation/serving.json"
    if shared.exists() and read(shared) != serving:
        raise ValueError("Base and SFT serving settings differ")
    write(shared, serving)
    destination = output / "evaluation" / ("smoke-" + label if mode == "smoke" else label)
    record = seal(dict(prepared=prepared["identity"], artifact=artifact["identity"], serving=serving))
    if (destination / "identity.json").exists() and read(destination / "identity.json") != record:
        raise ValueError("Evaluation identity changed")
    write(destination / "identity.json", record)
    spec = openai_compatible(base_url, "north-mini-code")
    for tier in ("F", "A"):
        path = destination / f"{tier}.progress.json"
        progress = read(path) if path.exists() else {}
        chosen = selection[tier][:1] if mode == "smoke" else selection[tier]
        for task_id in chosen:
            if task_id in progress:
                continue
            parent = REPO / f"items/tier_{tier.lower()}/dev"
            task = parent / task_id
            if not task.resolve().is_relative_to(parent.resolve()):
                raise ValueError("Only development tasks are permitted")
            common = dict(config_id="north-pilot-" + label,
                          reason="frozen development pilot; no test-split model selection")
            attempt = WORK / "north-pilot" / uuid.uuid4().hex
            print(f"{label}: {tier} {task_id}", flush=True)
            episode = (run_tier_f_samples([task], spec, run_root=attempt, **common)[0] if tier == "F"
                       else run_tasks([task], spec, run_root=attempt, grade_episodes=True, **common)[0])
            archived = destination / "episodes" / tier / task_id / uuid.uuid4().hex
            archived.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(episode.run_dir, archived)
            if not episode.valid or getattr(episode, "infrastructure_failure", False):
                raise RuntimeError(f"Infrastructure failure on {task_id}; saved unscored artifacts")
            saved = episode.to_dict()
            saved["run_dir"] = str(archived)
            progress[task_id] = saved
            write(path, progress)
        grades = [((progress[i].get("tier_f") or {}).get("grade") or {}) if tier == "F"
                  else (progress[i].get("grade") or {}) for i in chosen]
        write(destination / (f"{tier}.smoke.json" if mode == "smoke" else f"{tier}.json"),
              dict(tasks=len(chosen), passed=sum(bool(g.get("passed")) for g in grades),
                   tasks_passed=[i for i, g in zip(chosen, grades) if g.get("passed")],
                   cap_failures=sum(progress[i]["status"] == "cap_failure" for i in chosen),
                   unparseable_replies=sum(progress[i]["end_reason"] == "unparseable_reply" for i in chosen),
                   end_reasons=dict(Counter(progress[i]["end_reason"] for i in chosen)),
                   invalid_tool_calls=sum(len({c["tool_call_id"] for c in progress[i]["tool_calls"]
                        if not c.get("schema_valid", True)} | {c["tool_call_id"] for c in progress[i]["unknown_tool_calls"]}) for i in chosen)))
    if mode == "smoke":
        write(destination / "smoke-complete.json", seal(dict(evaluation=record["identity"],
            files={n: sha(destination / n) for n in ("F.smoke.json", "A.smoke.json")})))
        return
    questions = {q["id"]: q for q in load_split("dev")}
    path = destination / "K.progress.json"
    answers = read(path) if path.exists() else {}
    for question_id in selection["K"]:
        if question_id in answers:
            continue
        question = questions[question_id]
        body = dict(model="north-mini-code", messages=answer_prompt.build_messages(question["question"]),
                    max_tokens=cfg["evaluation"]["knowledge_max_tokens"], temperature=1.0, top_p=.95,
                    seed=42, chat_template_kwargs=dict(reasoning=True), stream=False)
        request = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as response:
            result = json.load(response)
        choice = result["choices"][0]
        answer = choice["message"].get("content") or ""
        routed = route_answer(question, answer, truncated=choice.get("finish_reason") == "length")
        answers[question_id] = dict(question_id=question_id, question=question["question"], answer=answer,
            reasoning=choice["message"].get("reasoning_content"), answer_sha256=identity(answer),
            rubric=question.get("rubric"), finish_reason=choice.get("finish_reason"), usage=result.get("usage"),
            rule_credit=routed.get("credit") if routed["route"] == "rules" else None, route=routed["route"])
        write(path, answers)
    write(destination / "K.json", dict(questions=len(answers), answers=answers))
    write(destination / "complete.json", seal(dict(evaluation=record["identity"],
        files={n: sha(destination / n) for n in ("F.json", "A.json", "K.json")})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--label", required=True, choices=("base", "smoke", "sft"))
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    args = parser.parse_args()
    evaluate(args.output, args.label, args.base_url, args.mode)
