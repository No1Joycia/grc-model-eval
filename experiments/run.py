"""Named, resumable Colab experiment stages. `plan` never launches GPU work."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from training.common import ROOT, identity, read_json, sha256, write_json
from experiments.artifacts import label_for, model_record
from experiments.campaign import frozen, load, spent_hours, stage


def paths(config, name):
    base = Path(config["output"]) / ("final" if name == "final" else "runs/" + name)
    return base, base / "prepared", base / "preflight.json"


def budget_config(config, name):
    if name != "final":
        return config
    record = read_json(Path(config["output"]) / "final/recipe.json")
    if identity({k: v for k, v in record.items() if k != "identity"}) != record["identity"]:
        raise ValueError("Final recipe identity changed")
    if sha256(Path(config["output"]) / "final/prepared/manifest.json") != record["prepared_sha256"]:
        raise ValueError("Frozen final training inputs changed")
    return dict(output=str(Path(config["output"]) / "final"), budget_hours=record["budget_hours"])


def child(config, name, action, arguments, seconds):
    from training.runtime import stream_command
    base, _, _ = paths(config, name)
    env = {"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1",
           "EXPERIMENT_STAGE_DEADLINE": str(time.time() + max(0, seconds - 300))}
    stream_command([sys.executable, "-u", "-m", "training." + action, *map(str, arguments)],
                   base / "logs" / f"{action}-{time.time_ns()}.log", env=env, cwd=ROOT)


def train_stage(config, name, smoke=False):
    base, prepared, preflight = paths(config, name)
    probe = read_json(preflight)
    if not probe["passed"] or probe["selected_context"] != config["context"]:
        raise ValueError("A passing preflight at the fixed context is required")
    output = base / ("smoke" if smoke else "train")
    if (output / "result.json").exists():
        from training.data import load_prepared
        result = read_json(output / "result.json")
        run_record = read_json(output / "run.json")
        if run_record["experiment"] != load_prepared(prepared)["identity"]:
            raise ValueError("Completed training belongs to different prepared inputs")
        if result["run"] != run_record["identity"] or not result.get("adapter_files"):
            raise ValueError("Completed training lacks verified adapter provenance")
        if smoke and not result["smoke_passed"]:
            raise RuntimeError("This recipe's smoke training failed; inspect its losses before proceeding")
        for filename, digest in result["adapter_files"].items():
            if sha256(output / "adapter" / filename) != digest:
                raise ValueError("Completed adapter checksum changed")
        print(f"Completed training exists: {output}")
        return
    if not smoke:
        result = base / "smoke/result.json"
        if not result.exists() or not read_json(result)["smoke_passed"]:
            raise RuntimeError("Run train --smoke for this recipe before full training")
    estimate = 0.25 if smoke else 3.2
    complete = sorted(output.glob("checkpoint-*/complete.json"),
                      key=lambda p: int(p.parent.name.split("-")[-1]), reverse=True)
    if complete and not smoke:
        total = read_json(prepared / "manifest.json")["config"]["max_steps"]
        estimate = max(0.3, 3.2 * (1 - int(complete[0].parent.name.split("-")[-1]) / total))
    with stage(budget_config(config, name), f"{name}: {'smoke' if smoke else 'train'}", estimate) as seconds:
        arguments = ["--prepared", prepared, "--preflight", preflight, "--output", output]
        if smoke:
            arguments += ["--smoke-steps", "12"]
        if (output / "run.json").exists():
            arguments += ["--resume"]
        child(config, name, "train", arguments, seconds)
    if not (output / "result.json").exists():
        print("Training paused at a verified checkpoint. Resume the same command; no completed model was declared.")


def finalize(config, hours):
    from experiments.report import report
    campaign = frozen(config)
    summary = report(config)
    selected = summary["recommendation"]
    if selected is None:
        raise RuntimeError("Cannot finalize: complete the initial experiments and Q&A grading first")
    if not 0 < hours <= 25:
        raise ValueError("Final-training budget must be between zero and 25 active hours")
    name, _, step_text = selected.partition("__step")
    root = Path(config["output"])
    source = root / "runs" / name / "prepared"
    training = read_json(root / "runs" / name / "train/result.json")
    selected_step = int(step_text) if step_text else int(Path(training["best_checkpoint"]).name.split("-")[-1])
    artifact = model_record(config, selected)
    record = dict(campaign=campaign["identity"], selected=selected, optimizer_steps=selected_step,
                  seed=config["training_seed"], budget_hours=hours, benchmark_commit=campaign["benchmark_commit"],
                  comparison_sha256=sha256(root / "comparison.json"), selected_artifact=artifact["identity"],
                  policy="fresh original base; both training categories; unchanged validation/test boundaries")
    record["identity"] = identity(record)
    path = root / "final/recipe.json"
    if path.exists():
        existing = read_json(path)
        expected = dict(record)
        expected.pop("identity")
        previous = {k: v for k, v in existing.items() if k not in ("identity", "prepared_sha256")}
        if previous != expected or sha256(root / "final/prepared/manifest.json") != existing["prepared_sha256"]:
            raise ValueError("Final recipe is already frozen and differs; use a new campaign for another final model")
        print("Verified existing final recipe")
        return
    destination = root / "final/prepared"
    if destination.exists():
        raise FileExistsError("Incomplete final preparation exists; inspect it before retrying")
    shutil.copytree(source, destination)
    manifest = read_json(destination / "manifest.json")
    manifest["config"].update(max_steps=selected_step, seed=config["training_seed"],
                               retain_steps=sorted({step for step in (150, 300, selected_step) if step <= selected_step}))
    manifest.pop("identity", None)
    manifest["identity"] = identity(manifest)
    write_json(destination / "manifest.json", manifest)
    record["prepared_sha256"] = sha256(destination / "manifest.json")
    record.pop("identity")
    record["identity"] = identity(record)
    write_json(path, record)
    print(f"Frozen final recipe: {selected}, {selected_step} optimizer steps. "
          f"Separate final-stage budget: {hours} h. Run preflight, smoke, train and export with --run final.")


def evaluation_model(config, name, checkpoint):
    if name in ("base", "current"):
        if checkpoint is not None:
            raise ValueError("Legacy models do not accept a campaign checkpoint")
        legacy = Path(config["legacy_experiment"])
        source = read_json(legacy / "prepared/manifest.json")["config"]["model"]
        campaign_source = read_json(Path(config["output"]) / "runs/mixed_control/prepared/manifest.json")["config"]["model"]
        if source != campaign_source:
            raise ValueError("Legacy model revision differs from campaign base")
        arm = "base" if name == "base" else "sft"
        model = legacy / "models" / f"{arm}-Q8_0.gguf"
        digest = model.with_suffix(".sha256").read_text().strip()
        if sha256(model) != digest:
            raise ValueError("Legacy model checksum mismatch")
        return name, model, digest
    label = label_for(name, checkpoint)
    record = model_record(config, label)
    model = Path(config["output"]) / "models" / label / "Nanbeige-Q8_0.gguf"
    return label, model, record["files"][model.name]


@contextmanager
def server(config, label, source, digest):
    work = Path(os.environ.get("EXPERIMENT_WORK", "/content/nanbeige-campaign-work"))
    work.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(work).free < source.stat().st_size + 2**30:
        raise RuntimeError("Insufficient runtime disk for model copy")
    local = work / "evaluation-Q8_0.gguf"
    shutil.copy2(source, local)
    if sha256(local) != digest:
        raise ValueError("Local inference copy failed checksum verification")
    llama = work / "llama"
    from serve.runtime import install
    logs = Path(config["output"]) / "evaluation-logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = install(ROOT / "serve", llama, logs / "llama-install.log")
    env.update(GGUF=str(local),
               LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"enable_thinking":false}',
               HOST="127.0.0.1")
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        env["PORT"] = str(reservation.getsockname()[1])
    url = f"http://127.0.0.1:{env['PORT']}/v1"
    with (logs / f"{label}-server-{time.time_ns()}.log").open("w") as log:
        process = subprocess.Popen(["bash", str(ROOT / "serve/run_local.sh"), "nanbeige42", "q8_0"],
                                   env=env, stdout=log, stderr=log)
        try:
            for _ in range(600):
                if process.poll() is not None:
                    log.flush()
                    tail = (logs / Path(log.name).name).read_text(errors="replace")[-6000:]
                    raise RuntimeError(f"Inference server failed; inspect evaluation-logs.\n{tail}")
                try:
                    with urllib.request.urlopen(url.removesuffix("/v1") + "/health", timeout=2):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise RuntimeError("Inference server did not become ready in ten minutes")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def evaluate(config, campaign_path, name, checkpoint, mode):
    from experiments import harness
    if name == "final":
        raise ValueError("Final models go to the existing benchmark, not further development selection")
    if not harness.ready(config):
        raise RuntimeError("Run the notebook's headless-harness setup cell before evaluating")
    label, model, digest = evaluation_model(config, name, checkpoint)
    with stage(config, f"{label}: evaluate {mode}", 0.5 if mode == "smoke" else 0.8 if mode == "screen" else 1.7) as seconds:
        started = time.monotonic()
        with server(config, label, model, digest) as url:
            harness.invoke(config, ["--campaign", str(campaign_path.resolve()), "--label", label,
                                    "--model-sha256", digest, "--base-url", url, "--mode", mode,
                                    "--seconds", str(max(0, seconds - (time.monotonic() - started) - 60))],
                           label + "-" + mode)


def plan(config):
    output = Path(config["output"])
    print(json.dumps(dict(campaign=config["name"], output=str(output), target_active_hours=config["budget_hours"],
                          spent_active_hours=spent_hours(config), initial_runs={name: config["runs"][name] for name in config["initial_runs"]},
                          optional_runs=[name for name, recipe in config["runs"].items() if recipe.get("optional")],
                          estimates_hours={"preflight": 0.15, "training_smoke": 0.25, "training": 3.2,
                                           "pilot_export": 0.6, "harness_setup": 0.75, "pilot_evaluation_per_model": 1.7},
                          prerequisites={"dataset": Path(config["dataset"]).is_dir(), "benchmark": Path(config["bench"]).is_dir(),
                                         "legacy_run": (Path(config["legacy_experiment"]) / "train/run.json").is_file()},
                          note="Estimates are not billing measurements or runtime guarantees. "
                               "Run named stages; optional experiments and final training never start automatically."), indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "prepare", "preflight", "train", "export", "evaluate", "report", "finalize", "recover"))
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--run")
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "screen", "pilot"), default="pilot")
    parser.add_argument("--final-budget-hours", type=float, default=6)
    args = parser.parse_args(argv)
    config = load(args.campaign)
    if args.checkpoint is not None and (args.command not in ("export", "evaluate") or args.run == "final"):
        parser.error("--checkpoint is only for development export/evaluate; the final recipe is already frozen")
    if args.smoke and args.command != "train":
        parser.error("--smoke is a training check; use evaluate --mode smoke for execution checks")
    if args.command == "recover" and args.run not in (None, "final"):
        parser.error("recover takes no run name, or --run final for the final ledger")
    if args.command == "plan":
        plan(config)
        return
    if args.command == "prepare":
        from experiments.prepare import prepare
        with stage(config, "prepare", 0.3):
            prepare(config)
        return
    frozen(config)
    if args.command in ("preflight", "train", "export", "evaluate"):
        allowed = set(config["runs"]) | ({"base", "current"} if args.command == "evaluate" else {"final"})
        if args.run not in allowed:
            parser.error("--run must name a configured recipe or an allowed baseline/final stage")
    if args.command == "preflight":
        base, prepared, probe = paths(config, args.run)
        if probe.exists():
            from training.data import load_prepared
            if read_json(probe)["experiment"] != load_prepared(prepared)["identity"]:
                raise ValueError("Existing preflight belongs to different prepared data")
            if not read_json(probe)["passed"]:
                raise RuntimeError("Saved preflight failed; inspect it and retain it as evidence before retrying in a new run")
            print("Existing preflight retained; training additionally verifies GPU and package versions")
            return
        with stage(budget_config(config, args.run), args.run + ": preflight", 0.15) as seconds:
            if shutil.disk_usage(base).free < 6 * 2**30:
                raise RuntimeError("Need at least 6 GiB free destination space for checkpoints and adapters")
            child(config, args.run, "preflight", ["--prepared", prepared, "--output", probe], seconds)
    elif args.command == "train":
        train_stage(config, args.run, args.smoke)
    elif args.command == "export":
        from experiments.artifacts import export
        with stage(budget_config(config, args.run), args.run + ": export", 0.8 if args.run == "final" else 0.6):
            export(config, args.run, args.checkpoint, final=args.run == "final")
    elif args.command == "evaluate":
        evaluate(config, args.campaign, args.run, args.checkpoint, args.mode)
    elif args.command == "report":
        from experiments.report import report
        report(config)
    elif args.command == "finalize":
        finalize(config, args.final_budget_hours)
    elif args.command == "recover":
        ledger_config = budget_config(config, "final") if args.run == "final" else config
        lock = Path(ledger_config["output"]) / "active-stage.lock"
        if not lock.exists():
            print("No interrupted stage lock")
            return
        ledger = read_json(Path(ledger_config["output"]) / "ledger.json")
        for row in ledger:
            if row["status"] == "running":
                row["status"] = "abandoned after runtime interruption; reserved estimate retained"
        write_json(Path(ledger_config["output"]) / "ledger.json", ledger)
        lock.unlink()
        print("Released interrupted-stage lock; its reserved budget remains charged. Never use this while a stage is running.")


if __name__ == "__main__":
    main()
