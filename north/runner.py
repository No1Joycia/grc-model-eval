"""Explicit VM stages. Plan is read-only; checks never launches the full pilot."""
import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile

from north.common import ROOT, check_files, config, files, identity, read, seal, sha, verified, write

PYTHON = Path("/opt/qoherent/north-training-v1/bin/python")
BOOT = Path("/opt/qoherent/bootstrap/bin/python")
BENCH = Path("/opt/u2604/root/grc-bench-colab")
PARENT = Path("/content/drive/MyDrive/grc-finetune/campaigns/nanbeige-recipes-v1-eval-repair-v1")


def remaining(timer, now=None):
    elapsed = max(0., (time.time() if now is None else now) - timer["started_epoch"])
    return min(timer["max_hours"], (timer["remaining_usd"] - timer["reserve_usd"]) / timer["hourly_usd"]) * 3600 - elapsed


def valid_budget(balance, rate, hours, elapsed):
    if (not all(math.isfinite(v) for v in (balance, rate, hours, elapsed))
            or not 15 < balance <= 80 or rate <= 0 or not 0 < hours <= 40 or not 0 <= elapsed < hours):
        raise ValueError("Use actual balance <= US$80, positive rate, <=40h, and elapsed time since resume")


def validate_package():
    record = read(ROOT / "PACKAGE.json")
    check_files(ROOT, record["files"])
    return identity(record)


def env(args):
    return dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
        HF_HOME=str(args.scratch / "hf-cache"), UV_CACHE_DIR=str(args.scratch / "uv-cache"), TOKENIZERS_PARALLELISM="false",
        USE_HUB_KERNELS="NO",
        PATH=str(BOOT.parent) + ":" + os.environ.get("PATH", ""))


@contextlib.contextmanager
def lock():
    import fcntl
    with Path("/opt/qoherent/runner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(args, command, name, hours=1):
    allowance = remaining(verified(args.output / "budget.json"))
    if allowance < 600:
        raise RuntimeError("Session allowance exhausted; back up and hibernate manually")
    timeout = min(hours * 3600, allowance - 300)
    log = args.output / "logs" / f"{name}-{time.time_ns()}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print("Running", name, "log:", log, "wall limit hours:", round(timeout/3600, 2), flush=True)
    with log.open("w") as stream:
        process = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env(args),
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        begun = time.monotonic()
        try:
            while process.poll() is None:
                if time.monotonic() - begun > timeout:
                    raise TimeoutError(f"Stage {name} exceeded its wall allowance; checkpoints retained")
                print(f"{name}: running, elapsed {(time.monotonic()-begun)/60:.1f} min", flush=True)
                time.sleep(30)
            if process.returncode:
                raise RuntimeError(f"Stage {name} failed ({process.returncode}); inspect {log}")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    backup(args)


def backup(args):
    target = "qoherent-drive:grc-finetune/hyperstack-runs/north-hs-pilot-01/campaign"
    command = ["rclone", "--config", str(args.rclone_config)]
    rebuildable = ["models/base/North-Q8_0.gguf", "models/smoke/North-Q8_0.gguf"]
    exclusions = ["--exclude", "backup-ok.json"]
    for path in rebuildable:
        exclusions += ["--exclude", "/" + path]
    subprocess.run(command + ["copy", str(args.output), target, "--checksum", *exclusions,
        "--transfers", "4", "--stats", "30s", "--stats-one-line", "--stats-log-level", "NOTICE"], check=True, timeout=3600)
    subprocess.run(command + ["check", str(args.output), target, "--one-way", *exclusions], check=True, timeout=3600)
    write(args.output / "backup-ok.json", seal(dict(time_epoch=time.time(), target=target,
        excluded_rebuildable_files=rebuildable,
        policy="Base and disposable smoke Q8 files remain local with backed-up checksum/rebuild manifests. Unique adapters, results and SFT Q8 export are included.")))
    subprocess.run(command + ["copyto", str(args.output / "backup-ok.json"), target + "/backup-ok.json"], check=True, timeout=60)
    print("Verified Drive backup:", target, flush=True)


def session(args):
    validate_package()
    if (not args.output.resolve().is_relative_to(Path("/content"))
            or args.output.resolve().is_relative_to(args.scratch.resolve())
            or args.scratch.resolve().is_relative_to(args.output.resolve())):
        raise ValueError("Results must be under /content for the harness; results and scratch must be separate trees")
    valid_budget(args.balance, args.rate, args.max_hours, args.elapsed_hours)
    if (args.output / "budget.json").exists():
        raise FileExistsError("Session timer already exists. It cannot be reset by rerunning setup.")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    write(args.output / "budget.json", seal(dict(started_epoch=time.time()-args.elapsed_hours*3600,
        remaining_usd=args.balance, reserve_usd=15, hourly_usd=args.rate, max_hours=args.max_hours,
        machine_id=Path("/etc/machine-id").read_text().strip(), output=str(args.output),
        scratch=str(args.scratch), package=validate_package(),
        note="Estimate only. GPU billing continues after failure/completion. No automatic hibernation.")))


def setup(args):
    if shutil.disk_usage("/").free < 12 * 2**30:
        raise RuntimeError("Need 12 GiB free root disk for the separate North training environment")
    if os.stat(args.scratch).st_dev == os.stat("/").st_dev:
        raise RuntimeError("Scratch is on the root disk. Select the existing large mounted data disk explicitly.")
    if (os.stat(args.output).st_dev == os.stat(args.scratch).st_dev
            and shutil.disk_usage(args.scratch).free < 560 * 2**30):
        raise RuntimeError("Shared scratch/results filesystem needs 560 GiB free; inspect disk usage before proceeding")
    if shutil.disk_usage(args.scratch).free < 360 * 2**30:
        raise RuntimeError("Need 360 GiB free scratch for the North base, smoke and pilot conversion artifacts")
    if shutil.disk_usage(args.output).free < 100 * 2**30:
        raise RuntimeError("Need 100 GiB free results disk for base, smoke and SFT Q8 files; use --output on a larger disk")
    parent = read(PARENT / "campaign.json")
    if parent["identity"] != "afff413cb560f4d2629461806f72189ea5894b1cd2b685ec91d75660ee7da084":
        raise ValueError("Expected completed repaired Nanbeige campaign is missing")
    if sha(BENCH / "SNAPSHOT.json") != read(ROOT / "north/upstream.json")["benchmark_snapshot_sha256"]:
        raise ValueError("Installed headless benchmark differs; do not replace it automatically")
    harness = read(PARENT / "harness.json")
    write(args.output / "harness.json", harness)
    run(args, ["bash", ROOT / "north/setup.sh"], "install", 1)
    run(args, [PYTHON, "-m", "north.runner", *worker_args(args), "environment"], "environment", .25)
    run(args, [BOOT, "-m", "north.runner", *worker_args(args), "harness-preflight"], "harness-preflight", .5)
    run(args, [PYTHON, "-m", "north.runner", *worker_args(args), "prepare"], "prepare", 2)
    write(args.output / "setup-passed.json", seal(dict(package=validate_package(),
        prepared=verified(args.output / "prepared/manifest.json")["identity"])))


def worker_args(args):
    return ["--output", str(args.output), "--scratch", str(args.scratch),
            "--rclone-config", str(args.rclone_config)]


def harness_preflight(args):
    from experiments.harness import helpers
    helper = helpers(dict(output=str(args.output), bench=str(ROOT / "benchmark/grc-bench-colab")))
    helper["HOST_PKG"] = ROOT / "benchmark/grc-bench-colab"
    helper["INNER_ENV"].update(read(args.output / "harness.json")["environment"])
    helper["DRIVE_OUT"] = args.output / "harness-logs" / helper["STAMP"]
    helper["GPU"] = {}
    command = (shlex.join([str(helper["AGENT"] / ".venv/bin/python"), "-m", "grcbench.common.dev_preflight",
                          "--selection", str(ROOT / "north/selection.json")])
        + " && cd /root/grc-bench-colab && ./gb env && ./gb tier-a smoke --no-probe --no-report")
    code, _, _ = helper["run_in"](command, "north_cpu_preflight", name="pins-dev-and-golden",
        timeout=900, show=100, env={"PYTHONPATH": str(helper["PKG"] / "src")})
    helper["save"]()
    if code:
        raise RuntimeError("Installed headless harness pins, DEV approval or golden replay failed")
    write(args.output / "harness-preflight.json", seal(dict(passed=True,
        benchmark_snapshot_sha256=sha(BENCH / "SNAPSHOT.json"))))


def environment(args):
    import torch
    packages = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in importlib.metadata.distributions()}
    for package, commit in (("transformers", config()["transformers_commit"]), ("peft", config()["peft_commit"])):
        direct = json.loads(importlib.metadata.distribution(package).read_text("direct_url.json"))
        if direct.get("vcs_info", {}).get("commit_id") != commit:
            raise ValueError("Installed source commit differs: " + package)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if "A100" not in torch.cuda.get_device_name() or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30:
        raise RuntimeError("This pilot requires the existing A100 80 GB VM")
    record = seal(dict(packages=packages, gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda, package=validate_package(), runtime_policy=dict(hub_kernels=False),
        pip_freeze=subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
            if importlib.util.find_spec("pip") else "uv environment; see package versions"))
    path = args.output / "environment.json"
    if path.exists() and read(path) != record:
        raise ValueError("Environment changed; create a new campaign rather than resume")
    write(path, record)


@contextlib.contextmanager
def server(args, label):
    artifact = verified(args.output / "models" / label / "artifact.json")
    check_files(args.output / "models" / label, artifact["files"])
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    binary = args.scratch / "llama/llama-server"
    command = [binary, "-m", args.output / "models" / label / "North-Q8_0.gguf",
        "--alias", "north-mini-code", "--host", "127.0.0.1", "--port", str(port),
        "-c", "65536", "-np", "1", "-ngl", "all", "-ctk", "q8_0", "-ctv", "q8_0",
        "-fa", "on", "--jinja", "--chat-template-file", ROOT / "north/chat_template.jinja",
        "--chat-template-kwargs", '{"reasoning":true}', "--no-context-shift",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "0", "--seed", "42", "--sse-ping-interval", "30"]
    log = args.output / "logs" / f"{label}-server-{time.time_ns()}.log"
    environment = dict(env(args), LD_LIBRARY_PATH=str(binary.parent) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    with log.open("w") as stream:
        process = subprocess.Popen(list(map(str, command)), env=environment, stdout=stream,
                                   stderr=subprocess.STDOUT)
        url = f"http://127.0.0.1:{port}/v1"
        try:
            for _ in range(600):
                if process.poll() is not None:
                    raise RuntimeError(f"North inference failed; inspect {log}")
                try:
                    with urllib.request.urlopen(url.removesuffix("/v1") + "/health", timeout=2):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise RuntimeError("North inference did not become ready in ten minutes")
            yield url
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def evaluate(args, label, mode):
    from experiments.harness import helpers
    if mode == "smoke":
        destination = args.output / "evaluation" / ("smoke-" + label)
        marker = destination / "smoke-complete.json"
        if marker.exists():
            completed = verified(marker)
            check_files(destination, completed["files"])
            previous = verified(destination / "identity.json")
            artifact = verified(args.output / "models" / label / "artifact.json")
            prepared = verified(args.output / "prepared/manifest.json")
            if (completed["evaluation"] != previous["identity"]
                    or previous["artifact"] != artifact["identity"]
                    or previous["prepared"] != prepared["identity"]
                    or previous["serving"]["settings"] != config()["evaluation"]
                    or previous["serving"]["template_sha256"] != sha(ROOT / "north/chat_template.jinja")
                    or sha(BENCH / "SNAPSHOT.json") != prepared["benchmark_snapshot_sha256"]):
                raise ValueError("Completed smoke inputs or runtime changed")
            check_files(args.output / "models" / label, artifact["files"])
            print("Verified existing completed agent smoke:", label, flush=True)
            return
    with server(args, label) as url:
        # A harmless synthetic tool request verifies server parsing before any
        # benchmark task. Passing an episode is not required for a wiring smoke.
        tool = dict(type="function", function=dict(name="echo", description="Echo text",
            parameters=dict(type="object", properties=dict(text=dict(type="string")), required=["text"])))
        body = dict(model="north-mini-code", messages=[dict(role="user", content="Call echo with text READY.")],
            tools=[tool], tool_choice=dict(type="function", function=dict(name="echo")),
            max_tokens=1024, temperature=1., top_p=.95, seed=42, chat_template_kwargs=dict(reasoning=True))
        request = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as response:
            probe = json.load(response)
        calls = probe["choices"][0]["message"].get("tool_calls") or []
        if not calls or calls[0]["function"]["name"] != "echo":
            raise RuntimeError("North synthetic tool-call parsing check failed")
        arguments = calls[0]["function"]["arguments"]
        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(arguments.get("text"), str):
            raise RuntimeError("North tool arguments were not decoded correctly")
        write(args.output / "probes" / f"{label}-{mode}.json", probe)
        # The same probe precedes base/SFT tasks and is never a scored task.
        helper = helpers(dict(output=str(args.output), bench=str(ROOT / "benchmark/grc-bench-colab")))
        helper["HOST_PKG"] = ROOT / "benchmark/grc-bench-colab"
        helper["INNER_ENV"].update(read(args.output / "harness.json")["environment"])
        helper["DRIVE_OUT"] = args.output / "harness-logs" / helper["STAMP"]
        helper["GPU"] = {}
        command = shlex.join([str(helper["AGENT"] / ".venv/bin/python"), "-u", "-m", "north.evaluate",
            "--output", str(args.output), "--label", label, "--base-url", url, "--mode", mode])
        code, _, _ = helper["run_in"](command, "north_evaluation", name=label + "-" + mode,
            show=100, timeout=4*3600, env={"PYTHONPATH": str(ROOT) + ":" + str(helper["PKG"] / "src")})
        helper["save"]()
        if code:
            raise RuntimeError(f"Headless evaluation failed: {label}/{mode}")


def checks(args):
    verified(args.output / "setup-passed.json")
    def export_smoke(label):
        run(args, [PYTHON, "-u", "-m", "north.export", "--output", args.output,
                   "--scratch", args.scratch, "--label", label], "export-" + label, 3)
        run(args, [BOOT, "-u", "-m", "north.runner", *worker_args(args), "evaluate", "--label", label,
                   "--mode", "smoke"], "evaluate-" + label + "-smoke", 1)
    export_smoke("base")
    for mode in ("preflight", "smoke"):
        run(args, [PYTHON, "-u", "-m", "north.train", "--output", args.output, "--mode", mode], mode, 2)
    export_smoke("smoke")
    write(args.output / "checks-passed.json", seal(dict(package=validate_package(),
        prepared=verified(args.output / "prepared/manifest.json")["identity"],
        preflight=verified(args.output / "feasibility/complete.json")["identity"],
        smoke=verified(args.output / "smoke/complete.json")["identity"],
        note="Full training has NOT started. Review speed, disk, memory and remaining credit first.")))
    probe = verified(args.output / "feasibility/complete.json")
    exposure = read(args.output / "prepared/cohort-report.json")
    estimate = probe["seconds"] * exposure["input_tokens"] / config()["context"] * 2 / 3600
    print(f"Checks passed. Conservative token-scaled training planning estimate: {estimate:.1f}h. "
          "Not a runtime guarantee. Review before pilot --execute.", flush=True)


def pilot(args):
    if not args.execute:
        print("Plan: matched base DEV evaluation -> 307-step mixed pilot -> Q8 export -> SFT DEV evaluation -> report.\n"
              "Requires checks-passed.json and an explicit pilot --execute command. No GPU work started.")
        return
    check = verified(args.output / "checks-passed.json")
    if check["package"] != validate_package():
        raise ValueError("Checks belong to different source code")
    run(args, [BOOT, "-u", "-m", "north.runner", *worker_args(args), "evaluate", "--label", "base", "--mode", "pilot"], "evaluate-base", 4)
    run(args, [PYTHON, "-u", "-m", "north.train", "--output", args.output, "--mode", "pilot"], "train-pilot", 24)
    run(args, [PYTHON, "-u", "-m", "north.export", "--output", args.output, "--scratch", args.scratch, "--label", "sft"], "export-sft", 3)
    run(args, [BOOT, "-u", "-m", "north.runner", *worker_args(args), "evaluate", "--label", "sft", "--mode", "pilot"], "evaluate-sft", 4)
    from north.report import report
    report(args.output)
    print("Pilot complete; Q&A human review pending. GPU still bills: verify backup then hibernate manually.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/content/north-results"))
    parser.add_argument("--scratch", type=Path, default=Path("/ephemeral/qoherent-north-v1"))
    parser.add_argument("--rclone-config", type=Path, default=Path("/home/ubuntu/.config/rclone/rclone.conf"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    start = sub.add_parser("session")
    start.add_argument("--balance", type=float, required=True)
    start.add_argument("--rate", type=float, required=True)
    start.add_argument("--max-hours", type=float, default=36)
    start.add_argument("--elapsed-hours", type=float, required=True)
    for name in ("setup", "checks", "backup", "environment", "prepare", "harness-preflight", "status"):
        sub.add_parser(name)
    run_parser = sub.add_parser("pilot")
    run_parser.add_argument("--execute", action="store_true")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--label", choices=("base", "smoke", "sft"), required=True)
    evaluation.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    args = parser.parse_args()
    if args.command == "plan" or (args.command == "pilot" and not args.execute):
        if args.command == "pilot":
            pilot(args)
        else:
            print(json.dumps(dict(config=config(), package_present=(ROOT / "PACKAGE.json").is_file(),
                sequence=["session", "setup", "checks", "REVIEW", "pilot --execute"],
                storage="100 GiB results + 360 GiB scratch; paths must be actual mounted disks",
                reserve_usd=15, note="VM remains hibernated during local preparation"), indent=2))
        return
    if sys.platform != "linux" or os.geteuid() != 0:
        raise RuntimeError("Use sudo on the existing Hyperstack VM")
    if args.command == "status":
        timer = verified(args.output / "budget.json")
        print(json.dumps(dict(remaining_estimated_hours=remaining(timer)/3600,
            completed=[p.relative_to(args.output).as_posix() for p in args.output.rglob("complete.json")],
            backup=read(args.output / "backup-ok.json") if (args.output / "backup-ok.json").exists() else None), indent=2))
        return
    if args.command == "session":
        with lock():
            session(args)
        return
    timer = verified(args.output / "budget.json")
    if (timer["package"] != validate_package() or timer["output"] != str(args.output)
            or timer["scratch"] != str(args.scratch)
            or timer["machine_id"] != Path("/etc/machine-id").read_text().strip()):
        raise ValueError("Session machine, paths or source code changed")
    # Internal workers run under their parent's global lock and backup handler.
    if args.command in ("environment", "prepare", "evaluate", "harness-preflight"):
        if args.command == "prepare":
            from north.prepare import prepare
            prepare(args.output, ROOT / "benchmark/grc-bench-colab")
        elif args.command == "environment":
            environment(args)
        elif args.command == "harness-preflight":
            harness_preflight(args)
        else:
            evaluate(args, args.label, args.mode)
        return
    with lock():
        try:
            if args.command == "setup":
                setup(args)
            elif args.command == "checks":
                checks(args)
            elif args.command == "pilot":
                pilot(args)
        except BaseException as error:
            write(args.output / "last-failure.json", dict(time_epoch=time.time(), error=str(error), command=args.command))
            print("Stopped on error. Backing up. GPU remains billable; hibernate manually after verified backup.", flush=True)
            raise
        finally:
            backup(args)


if __name__ == "__main__":
    main()
