"""Development-only F/A evaluation of the frozen Nanbeige SFT experiment.

Runs inside GRC-Bench's pinned Ubuntu environment. Kept outside training/ so
the completed experiment's training-code identity remains unchanged.
"""
import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path


def evaluate(args):
    sys.path[:0] = [str(args.code), str(args.bench / "src")]
    from training.common import read_json, sha256, write_json
    from training.data import load_prepared
    from training.evaluate import server_settings

    manifest = load_prepared(args.prepared)
    snapshot = read_json(args.bench / "SNAPSHOT.json")
    if snapshot["commit"] != manifest["config"]["benchmark_commit"]:
        raise ValueError("Benchmark snapshot differs from the frozen experiment")
    # An offline source snapshot has no .git directory. Verify the actual source
    # bytes against the build manifest instead of pretending it is a checkout.
    for name, digest in snapshot["files"].items():
        if sha256(args.bench / name) != digest:
            raise ValueError(f"Benchmark snapshot changed: {name}")
    for name, digest in manifest["benchmark"].items():
        if name.startswith("items/") and sha256(args.bench / name) != digest:
            raise ValueError(f"Frozen benchmark fixture changed: {name}")
    signature = dict(experiment=manifest["identity"], precision="Q8_0",
                     server=server_settings(args.base_url), thinking=False,
                     temperature=0.6, knowledge_max_tokens=1536)
    if signature != read_json(args.reference / "comparison.json"):
        raise ValueError("Server settings differ from the original Q&A comparison")
    args.output.mkdir(parents=True, exist_ok=True)
    identity = dict(comparison=signature, snapshot=sha256(args.bench / "SNAPSHOT.json"),
                    runner=sha256(__file__), selection=read_json(args.prepared / "evaluation.json"))
    identity_path = args.output / "execution_identity.json"
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError("Evaluation identity changed; choose a new output folder")
    write_json(identity_path, identity)

    from grcbench.common.environment import check_pins
    from grcbench.common.paths import WORK
    from grcbench.tier_a.models import openai_compatible
    from grcbench.tier_a.runner import EpisodeResult, run_tasks
    from grcbench.tier_a.tier_f_mode import run_tier_f_samples
    from grcbench.e2e import _funnel
    check_pins()
    selected = identity["selection"][args.tier]
    tasks = [args.bench / f"items/tier_{args.tier.lower()}/dev" / name for name in selected]
    if any(not task.resolve().is_relative_to((args.bench / f"items/tier_{args.tier.lower()}/dev").resolve())
           or not task.is_dir() for task in tasks):
        raise ValueError("Selection must contain existing development tasks only")
    progress_path = args.output / args.arm / f"{args.tier}.progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {}
    spec = openai_compatible(args.base_url, "nanbeige42")
    common = dict(config_id="nanbeige-sft-" + args.arm,
                  reason="frozen matched dev comparison; offline verified source snapshot")
    for task in tasks[:args.limit or None]:
        if task.name in progress:
            print(f"Already saved: {args.arm} {args.tier} {task.name}", flush=True)
            continue
        print(f"Running: {args.arm} {args.tier} {task.name}", flush=True)
        attempt = WORK / "nanbeige-sft" / args.arm / args.tier / uuid.uuid4().hex[:12]
        if args.tier == "F":
            episode = run_tier_f_samples([task], spec, run_root=attempt, **common)[0]
        else:
            episode = run_tasks([task], spec, run_root=attempt, grade_episodes=True, **common)[0]
        archive = args.output / args.arm / "episodes" / args.tier / task.name / episode.run_id
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(episode.run_dir, archive, dirs_exist_ok=True)
        if not episode.valid:
            raise RuntimeError(f"Infrastructure error on {task.name}; logs saved at {archive}. Rerun after fixing it.")
        saved = episode.to_dict()
        saved["run_dir"] = str(archive)
        progress[task.name] = saved
        write_json(progress_path, progress)
    if not all(task.name in progress for task in tasks):
        print("Smoke complete. Full cell continues from these saved tasks.", flush=True)
        return
    episodes = [EpisodeResult.from_dict(progress[task.name]) for task in tasks]
    grades = [((e.tier_f or {}).get("grade") or {}) if args.tier == "F" else (e.grade or {}) for e in episodes]
    invalid = sum(len({c["tool_call_id"] for c in e.tool_calls if not c.get("schema_valid", True)} |
                      {c["tool_call_id"] for c in e.unknown_tool_calls}) for e in episodes)
    result = dict(tier=args.tier, tasks=len(tasks), passed=sum(bool(g.get("passed")) for g in grades),
                  valid=sum(e.valid for e in episodes), caps=sum(e.cap_failure for e in episodes),
                  invalid_tool_calls=invalid, seconds=sum(e.timing.get("episode_seconds", 0) for e in episodes),
                  funnel=_funnel(grades) if args.tier == "F" else None,
                  episodes=[dict(task=e.task_id, status=e.status, end_reason=e.end_reason,
                                 usage=e.usage, grade=g, run_dir=str(e.run_dir)) for e, g in zip(episodes, grades)])
    write_json(args.output / args.arm / f"{args.tier}.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "bench", "prepared", "reference", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--arm", choices=("base", "sft"), required=True)
    parser.add_argument("--tier", choices=("F", "A"), required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--limit", type=int, default=0)
    evaluate(parser.parse_args())
