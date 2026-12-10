"""Development-only evaluation inside the pinned headless-agent environment."""
import argparse
import json
from pathlib import Path
import shutil
import time
import uuid

from training.common import identity, read_json, sha256, write_json
from training.evaluate import server_settings
from experiments.campaign import frozen, load
from experiments.prepare import benchmark_commit


def execute(config, label, model_digest, base_url, mode="pilot", seconds=float("inf"), bench_path=None):
    manifest = frozen(config)
    name, separator, step = label.partition("__step")
    if (name not in set(config["runs"]) | {"base", "current"}
            or (separator and (not step.isdigit() or int(step) <= 0))):
        raise ValueError("Invalid evaluation label")
    bench = Path(bench_path or "/root/grc-bench-colab")
    if benchmark_commit(bench) != manifest["benchmark_commit"]:
        raise ValueError("Installed harness differs from frozen campaign")
    selection = read_json(Path(config["output"]) / "shared/selection.json")
    signature = dict(server=server_settings(base_url), precision="Q8_0", thinking=False,
                     knowledge_max_tokens=1536, temperature=0.6,
                     serving=manifest["serving_config_sha256"])
    if signature["server"].get("context") != 65536 or signature["server"].get("slots") != 1:
        raise ValueError("Campaign inference requires a 65536-token context and one server slot")
    output = Path(config["output"]) / "evaluation"
    shared = output / "serving.json"
    if shared.exists() and read_json(shared) != signature:
        raise ValueError("Serving settings differ from the campaign comparison")
    write_json(shared, signature)
    destination = output / label
    record = dict(campaign=manifest["identity"], model_sha256=model_digest,
                  serving=signature, selection=selection, label=label)
    record["identity"] = identity(record)
    if (destination / "identity.json").exists() and read_json(destination / "identity.json") != record:
        raise ValueError("Evaluation model/configuration changed; use a different checkpoint label")
    write_json(destination / "identity.json", record)
    from grcbench.common.environment import check_pins
    from grcbench.common.paths import WORK
    from grcbench.tier_a.models import openai_compatible
    from grcbench.tier_a.runner import EpisodeResult, run_tasks
    from grcbench.tier_a.tier_f_mode import run_tier_f_samples
    check_pins()
    spec = openai_compatible(base_url, "nanbeige42")
    deadline = time.monotonic() + seconds
    for tier in ("F", "A"):
        path = destination / f"{tier}.progress.json"
        progress = read_json(path) if path.exists() else {}
        count = 1 if mode == "smoke" else 2 if mode == "screen" else len(selection[tier])
        for task_id in selection[tier][:count]:
            if task_id in progress:
                continue
            cap = 900 if tier == "F" else 1800
            if deadline - time.monotonic() < cap + 300:
                print("Budget cannot accommodate another full episode; saved progress can resume", flush=True)
                return
            task = bench / f"items/tier_{tier.lower()}/dev" / task_id
            if not task.resolve().is_relative_to((bench / f"items/tier_{tier.lower()}/dev").resolve()):
                raise ValueError("Only development tasks are allowed")
            common = dict(config_id="nanbeige-campaign-" + label,
                          reason="frozen development recipe experiment; not a test-split run")
            attempt = WORK / "recipe-experiments" / uuid.uuid4().hex[:12]
            print(f"{label}: {tier} {task_id}", flush=True)
            if tier == "F":
                episode = run_tier_f_samples([task], spec, run_root=attempt, **common)[0]
            else:
                episode = run_tasks([task], spec, run_root=attempt, grade_episodes=True, **common)[0]
            archived = destination / "episodes" / tier / task_id / uuid.uuid4().hex[:12]
            archived.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(episode.run_dir, archived)
            if not episode.valid or getattr(episode, "infrastructure_failure", False):
                raise RuntimeError(f"Infrastructure error on {task_id}; unscored artifacts saved at {archived}")
            saved = episode.to_dict()
            saved["run_dir"] = str(archived)
            progress[task_id] = saved
            write_json(path, progress)
        full = all(task in progress for task in selection[tier])
        scored = selection[tier] if full else selection[tier][:count] if mode == "screen" else []
        if scored:
            episodes = [EpisodeResult.from_dict(progress[task]) for task in scored]
            grades = [((e.tier_f or {}).get("grade") or {}) if tier == "F" else (e.grade or {}) for e in episodes]
            filename = f"{tier}.json" if full else f"{tier}.screen.json"
            write_json(destination / filename, dict(
                identity=record["identity"], tasks=len(episodes), passed=sum(bool(g.get("passed")) for g in grades),
                cap_failures=sum(e.cap_failure for e in episodes),
                invalid_tool_calls=sum(len({c["tool_call_id"] for c in e.tool_calls if not c.get("schema_valid", True)} |
                                           {c["tool_call_id"] for c in e.unknown_tool_calls}) for e in episodes),
                seconds=sum(e.timing.get("episode_seconds", 0) for e in episodes),
                episodes=[dict(task=e.task_id, grade=g, run_dir=str(e.run_dir)) for e, g in zip(episodes, grades)]))
    if mode == "smoke":
        return
    from trial_eval.run_trial import ask
    from grcbench.tier_k.run import load_split, route_answer
    questions = {q["id"]: q for q in load_split("dev")}
    path = destination / "K.progress.json"
    answers = read_json(path) if path.exists() else {}
    for question_id in selection["K"]:
        if question_id in answers:
            continue
        if deadline - time.monotonic() < 900:
            print("Budget cannot accommodate another knowledge request; resume later", flush=True)
            return
        question = questions[question_id]
        response = ask(base_url.rstrip("/"), {"Content-Type": "application/json"},
                       "nanbeige42", question["question"], 1536, 0.6, False, 900)
        choice = response["choices"][0]
        text = choice["message"].get("content") or ""
        truncated = choice.get("finish_reason") == "length"
        routed = route_answer(question, text, truncated=truncated)
        # No judge API is invoked. Non-rule cases await blinded human grading.
        answers[question_id] = dict(question_id=question_id, question=question["question"], answer=text,
                                    answer_sha256=identity(text), rubric=question.get("rubric"),
                                    finish_reason=choice.get("finish_reason"), usage=response.get("usage"),
                                    rule_credit=routed.get("credit") if routed["route"] == "rules" else None,
                                    route=routed["route"])
        write_json(path, answers)
    write_json(destination / "K.json", dict(identity=record["identity"], questions=len(answers), answers=answers))
    full = all((destination / f"{tier}.json").exists() for tier in ("F", "A"))
    files = ("identity.json", "F.json", "A.json", "K.json") if full else (
        "identity.json", "F.screen.json", "A.screen.json", "K.json")
    write_json(destination / ("complete.json" if full else "screen-complete.json"), dict(identity=record["identity"],
               files={name: sha256(destination / name) for name in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--mode", choices=("smoke", "screen", "pilot"), default="pilot")
    parser.add_argument("--seconds", type=float, default=float("inf"))
    args = parser.parse_args()
    execute(load(args.campaign), args.label, args.model_sha256, args.base_url, args.mode, args.seconds)
