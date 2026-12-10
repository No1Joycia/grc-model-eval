"""Matched dev evaluation through the existing Q&A and headless-agent runners."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import uuid

from training.common import ROOT, read_json, rows, sha256, write_json
from training.data import load_prepared


def server_settings(base_url):
    root = base_url.rstrip("/").removesuffix("/v1")
    with urllib.request.urlopen(root + "/props", timeout=30) as response:
        props = json.load(response)
    if not str(props.get("build_info", "")).startswith("b12020-"):
        raise ValueError("The comparison requires llama.cpp b12020")
    generation = props.get("default_generation_settings") or {}
    return dict(build=props["build_info"], context=generation.get("n_ctx"),
                sampling=generation.get("params"), slots=props.get("total_slots"))


def evaluate(prepared, output, arm, tier, base_url, model, bench=None):
    manifest = load_prepared(prepared)
    prepared, output = Path(prepared), Path(output)
    settings = server_settings(base_url)
    signature = dict(experiment=manifest["identity"], precision="Q8_0", server=settings,
                     thinking=False, temperature=0.6, knowledge_max_tokens=1536)
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "comparison.json"
    if settings_path.exists() and read_json(settings_path) != signature:
        raise ValueError("Server settings differ from the frozen comparison")
    write_json(settings_path, signature)
    result_path = output / arm / f"{tier}.json"
    if result_path.exists():
        raise FileExistsError(f"Evaluation already completed: {result_path}")
    if tier == "K":
        answers = output / arm / "knowledge_answers.jsonl"
        answers.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "trial_eval/run_trial.py"),
                        "--base-url", base_url, "--model", model,
                        "--questions", str(prepared / "questions_dev.jsonl"), "--out", str(answers),
                        "--max-tokens", "1536", "--temperature", "0.6", "--thinking", "off"], check=True)
        records = list(rows(answers))
        scoring_environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        subprocess.run([sys.executable, str(ROOT / "trial_eval/score_trial.py"),
                        "--questions", str(prepared / "questions_dev.jsonl"), "--answers", str(answers)],
                       env=scoring_environment, check=True)
        proxy = read_json(answers.with_name(answers.stem + "_summary.json"))["overall"]
        result = dict(tier="K", questions=len(records),
                      truncated=sum(row.get("finish_reason") == "length" for row in records),
                      failed=sum(bool(row.get("error")) for row in records),
                      seconds=sum(row.get("seconds", 0) for row in records),
                      answers=str(answers.resolve()), reference_similarity_proxy=proxy,
                      correctness="requires rubric review")
    else:
        if bench is None:
            raise ValueError("Agent evaluation requires --bench pointing to the pinned Linux GRC-Bench checkout")
        bench = Path(bench)
        commit = subprocess.check_output(["git", "-C", str(bench), "rev-parse", "HEAD"], text=True).strip()
        if commit != manifest["config"]["benchmark_commit"]:
            raise ValueError("GRC-Bench checkout differs from the frozen experiment")
        for name, digest in manifest["benchmark"].items():
            if name.startswith("items/") and sha256(bench / name) != digest:
                raise ValueError(f"Frozen benchmark fixture changed: {name}")
        sys.path.insert(0, str(bench / "src"))
        from grcbench.common.environment import check_pins
        from grcbench.common.paths import WORK
        from grcbench.tier_a.models import openai_compatible
        check_pins()
        selection = read_json(prepared / "evaluation.json")
        tasks = [bench / f"items/tier_{tier.lower()}/dev" / name for name in selection[tier]]
        common = dict(config_id="nanbeige-sft-" + arm, reason="frozen matched dev comparison")
        spec = openai_compatible(base_url, model)
        from grcbench.tier_a.runner import EpisodeResult, run_tasks
        from grcbench.tier_a.tier_f_mode import run_tier_f_samples
        progress_path = output / arm / f"{tier}.progress.json"
        progress = read_json(progress_path) if progress_path.exists() else {}
        episodes = []
        for task in tasks:
            if task.name in progress:
                episode = EpisodeResult.from_dict(progress[task.name])
            else:
                attempt = WORK / "nanbeige-sft" / manifest["identity"][:12] / arm / tier / uuid.uuid4().hex[:12]
                if tier == "F":
                    episode = run_tier_f_samples([task], spec, run_root=attempt, **common)[0]
                else:
                    episode = run_tasks([task], spec, run_root=attempt, grade_episodes=True, **common)[0]
                if not episode.valid:
                    raise RuntimeError(f"Infrastructure error on {task.name}. Retry this evaluation command.")
                progress[task.name] = episode.to_dict()
                write_json(progress_path, progress)
            episodes.append(episode)
        grades = [((episode.tier_f or {}).get("grade") or {}) if tier == "F" else (episode.grade or {})
                  for episode in episodes]
        invalid_calls = 0
        for episode in episodes:
            invalid = {call["tool_call_id"] for call in episode.tool_calls if not call.get("schema_valid", True)}
            invalid.update(call["tool_call_id"] for call in episode.unknown_tool_calls)
            invalid_calls += len(invalid)
        from grcbench.e2e import _funnel
        result = dict(tier=tier, tasks=len(tasks), passed=sum(bool(grade.get("passed")) for grade in grades),
                      valid=sum(episode.valid for episode in episodes),
                      caps=sum(episode.cap_failure for episode in episodes),
                      invalid_tool_calls=invalid_calls,
                      seconds=sum(episode.timing.get("episode_seconds", 0) for episode in episodes),
                      funnel=_funnel(grades) if tier == "F" else None,
                      episodes=[dict(task=episode.task_id, status=episode.status, end_reason=episode.end_reason,
                                     usage=episode.usage, grade=grade, run_dir=str(episode.run_dir))
                                for episode, grade in zip(episodes, grades)])
    write_json(result_path, result)
    print(json.dumps(result, indent=2))


def report(output, training_run, preflight):
    output = Path(output)
    comparison = read_json(output / "comparison.json")
    run = read_json(Path(training_run) / "run.json")
    training = read_json(Path(training_run) / "result.json")
    probe = read_json(preflight)
    if run["experiment"] != comparison["experiment"] or probe["experiment"] != comparison["experiment"]:
        raise ValueError("Training, preflight and evaluation belong to different experiments")
    lines = ["# Nanbeige base and SFT development comparison", "",
             f"Experiment `{comparison['experiment']}`. Both arms use Q8_0 and the same recorded server settings.",
             "", "| Measure | Base | SFT |", "|---|---:|---:|"]
    for kind in ("qna", "trace"):
        key = f"eval_{kind}_loss"
        lines.append(f"| {kind} teacher-forced validation loss, QLoRA loading | "
                     f"{training['before'][key]:.4f} | {training['after'][key]:.4f} |")
    for tier in ("K", "F", "A"):
        results = [read_json(output / arm / f"{tier}.json") for arm in ("base", "sft")]
        if tier == "K":
            lines.append(f"| Knowledge answers / truncated | {results[0]['questions']} / {results[0]['truncated']} | "
                         f"{results[1]['questions']} / {results[1]['truncated']} |")
            for key in ("sem_best", "rougeL", "num_recall"):
                values = [result["reference_similarity_proxy"].get(key) for result in results]
                lines.append(f"| Knowledge {key} proxy | {values[0]} | {values[1]} |")
            lines.append(f"| Knowledge generation seconds | {results[0]['seconds']:.1f} | {results[1]['seconds']:.1f} |")
        else:
            lines.append(f"| Tier {tier} task acceptance | {results[0]['passed']} / {results[0]['tasks']} | "
                         f"{results[1]['passed']} / {results[1]['tasks']} |")
            lines.append(f"| Tier {tier} cap failures | {results[0]['caps']} | {results[1]['caps']} |")
            lines.append(f"| Tier {tier} invalid tool calls | {results[0]['invalid_tool_calls']} | {results[1]['invalid_tool_calls']} |")
            lines.append(f"| Tier {tier} episode seconds | {results[0]['seconds']:.1f} | {results[1]['seconds']:.1f} |")
            if tier == "F":
                for rung in ("V1", "V2", "V3", "V4", "V5"):
                    lines.append(f"| Flowgraphs reaching {rung} | {results[0]['funnel'][rung]} | {results[1]['funnel'][rung]} |")
    lines += ["", f"Training context was {probe['selected_context']} tokens. "
              f"Context filtering excluded {len(probe['excluded_for_context'])} training/validation conversations. "
              "Their IDs and source/family coverage are in the preflight report.",
              "Knowledge reference similarity is a proxy. Human or calibrated-judge correctness grading remains pending.",
              "The paired dev set contains 20 questions, 10 flowgraph tasks and 6 agent tasks. It is a pilot comparison.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--prepared", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--arm", required=True, choices=["base", "sft"])
    run.add_argument("--tier", required=True, choices=["K", "F", "A"])
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--bench", type=Path)
    summary = sub.add_parser("report")
    summary.add_argument("--output", required=True, type=Path)
    summary.add_argument("--training-run", required=True, type=Path)
    summary.add_argument("--preflight", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "report":
        report(args.output, args.training_run, args.preflight)
    else:
        evaluate(args.prepared, args.output, args.arm, args.tier, args.base_url, args.model, args.bench)
