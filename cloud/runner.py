"""Standalone VM orchestration around the unchanged, frozen Nanbeige campaign.

No command provisions or deletes cloud resources. Run on Ubuntu 24.04 as root
after bootstrap.sh; read-only plan/status and the tests also work locally.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile

SOURCE_SHA = "3985d09b70cf5639d2b4b17aa765c04b11ede8258c180e1d4a298b0d07cc5101"
ARCHIVE = "nanbeige-recipe-experiments-v1.zip"
PROJECT = Path("/content/drive/MyDrive/grc-finetune")
BUNDLE = Path("/content/nanbeige-campaign") / SOURCE_SHA[:12]
CAMPAIGN = PROJECT / "campaigns/nanbeige-recipes-v1"
HOME = Path("/opt/qoherent")
TRAIN_PYTHON = HOME / "training/bin/python"
BOOT_PYTHON = HOME / "bootstrap/bin/python"
AGENT_COMMIT = "6c98128"
CAMPAIGN_ID = "742b1e497aa3dbd587e0e480868197aaa379b87fbcc6de33aecf10d1ff9c251d"
SESSION = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def valid_session(value):
    if not SESSION.fullmatch(value):
        raise ValueError("Session must use 1-64 letters, numbers, hyphens or underscores")
    return value


def environment():
    # run_in uses the `python3` executable for its namespace helper (Python 3.12+).
    # The training process explicitly uses TRAIN_PYTHON (3.11), independently.
    return dict(os.environ, PYTHONPATH=str(BUNDLE), PYTHONDONTWRITEBYTECODE="1",
                PATH=str(BOOT_PYTHON.parent) + ":" + os.environ.get("PATH", ""),
                HF_HOME="/content/nanbeige-campaign-work/hf-cache")


def command(arguments, **kwargs):
    return subprocess.run(list(map(str, arguments)), check=True, **kwargs)


def require_vm():
    if sys.platform != "linux" or not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise RuntimeError("Use sudo with the Ubuntu VM runner; no cloud commands run locally")
    if sys.version_info < (3, 12):
        raise RuntimeError("Run this launcher with Python 3.12+; training has a separate Python 3.11")


@contextlib.contextmanager
def exclusive(session):
    import fcntl
    valid_session(session)
    path = HOME / "runner.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another runner operation is active in this session") from error
        yield


def rental_remaining(record, now=None):
    elapsed = max(0, (time.time() if now is None else now) - record["started_epoch"])
    maximum = min(record["max_hours"], record["resource_limit_usd"] / record["hourly_resource_usd"])
    return maximum * 3600 - elapsed


def rental(args):
    record = read(HOME / "sessions" / args.session / "rental.json")
    machine = Path("/etc/machine-id").read_text().strip()
    if record["machine_id"] != machine:
        raise RuntimeError("This rental timer belongs to another VM; use a new session")
    return record


def rental_gate(args, minimum_hours=0.1):
    remaining = rental_remaining(rental(args))
    if remaining < minimum_hours * 3600:
        raise RuntimeError("Rental allowance insufficient. Back up and hibernate/delete the VM")
    print(f"Estimated rental allowance remaining: {remaining / 3600:.2f} h", flush=True)
    return remaining


def start_rental(args):
    require_vm()
    path = HOME / "sessions" / args.session / "rental.json"
    if path.exists():
        raise FileExistsError("Rental timer already exists; it is never reset by rerunning setup")
    if not (all(math.isfinite(v) for v in (args.hours, args.limit_usd, args.hourly_usd, args.elapsed_hours))
            and 0 < args.hours <= 70 and 0 < args.limit_usd <= 100 and args.hourly_usd > 0):
        raise ValueError("Allowances must be positive; maximum is 70 hours and US$100 for resources")
    if not 0 <= args.elapsed_hours < args.hours:
        raise ValueError("Supply hours already elapsed since the VM entered ACTIVE, if any")
    write(path, dict(machine_id=Path("/etc/machine-id").read_text().strip(),
                     started_epoch=time.time() - args.elapsed_hours * 3600,
                     max_hours=args.hours, resource_limit_usd=args.limit_usd,
                     hourly_resource_usd=args.hourly_usd, reported_credit_usd=120,
                     note="Estimate only. It includes idle time and does not stop Hyperstack billing."))
    print("Timer started. Never reset it on this VM. Hyperstack billing remains authoritative.")


def rclone(args, *arguments):
    if not args.rclone_config:
        raise ValueError("Pass --rclone-config with the absolute path to your authorized rclone config")
    config = Path(args.rclone_config)
    if not config.is_file():
        raise FileNotFoundError(config)
    if ":" not in args.remote or not args.remote.endswith(":"):
        raise ValueError("--remote must be a configured remote name ending in ':'")
    return command(["rclone", "--config", config, *arguments])


def backup(args):
    require_vm()
    if not (CAMPAIGN / "campaign.json").is_file():
        raise RuntimeError("No campaign to back up")
    local = HOME / "sessions" / args.session
    (local / "backup-ok.json").unlink(missing_ok=True)
    target = args.remote + "grc-finetune/hyperstack-runs/" + args.session
    # copy, never sync: no remote deletions and no writes into the original campaign.
    rclone(args, "copy", str(CAMPAIGN), target + "/campaign", "--checksum", "--transfers", "4")
    rclone(args, "check", str(CAMPAIGN), target + "/campaign", "--one-way")
    rclone(args, "copy", str(local), target + "/runner", "--checksum", "--exclude", "runner.lock")
    write(local / "backup-ok.json", dict(time_epoch=time.time(), destination=target))
    # Upload the acknowledgement only after the campaign copy and check succeeded.
    rclone(args, "copyto", str(local / "backup-ok.json"), target + "/runner/backup-ok.json")
    print("Backup and remote checksum check passed:", target)


def extract_source(archive, destination=BUNDLE):
    archive, destination = Path(archive), Path(destination)
    if sha(archive) != SOURCE_SHA:
        raise ValueError("Wrong recipe ZIP: expected the exact package used for the completed campaign")
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if (not (destination / member.filename).resolve().is_relative_to(destination.resolve())
                    or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError("Unsafe ZIP member")
        record = json.loads(z.read("BUNDLE.json"))
        if set(z.namelist()) != set(record["files"]) | {"BUNDLE.json"}:
            raise ValueError("Unexpected bundle contents")
        for name, digest in record["files"].items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError("Corrupt bundle member: " + name)
            if name.endswith(".sh") and b"\r" in z.read(name):
                raise ValueError("Shell script has CRLF: " + name)
        z.extractall(destination)
    return destination


def fetch(args):
    require_vm()
    rental_gate(args, 0.5)
    marker = HOME / "sessions" / args.session / "fetch-in-progress.json"
    if (CAMPAIGN / "campaign.json").exists() and not marker.exists():
        raise RuntimeError("Campaign already exists: fetch never overwrites local results; use verify/stage")
    if shutil.disk_usage("/content").free < 35 * 2**30:
        raise RuntimeError("Need at least 35 GiB free for downloaded inputs before runtime caches")
    PROJECT.mkdir(parents=True, exist_ok=True)
    write(marker, dict(source="Drive original", restore_session=args.restore_session))
    rclone(args, "copyto", args.remote + "grc-finetune/" + ARCHIVE, str(PROJECT / ARCHIVE), "--checksum")
    extract_source(PROJECT / ARCHIVE)
    for relative in ("campaigns/nanbeige-recipes-v1", "nanbeige-sft-a100-v3/prepared",
                     "nanbeige-sft-a100-v3/train", "nanbeige-sft-a100-v3/models"):
        # Resumption needs original training provenance, prepared data and model checksums.
        rclone(args, "copy", args.remote + "grc-finetune/" + relative, str(PROJECT / relative), "--checksum")
    if args.restore_session:
        old = valid_session(args.restore_session)
        rclone(args, "copy", args.remote + "grc-finetune/hyperstack-runs/" + old + "/campaign",
               str(CAMPAIGN), "--checksum")
    if not (BUNDLE / "dataset/qoherent_v3/manifest.json").exists():
        sys.path.insert(0, str(BUNDLE))
        from training.colab import extract
        extract(BUNDLE / "qoherent_v3.zip", BUNDLE / "dataset")
    verify()
    marker.unlink()


def verify():
    if str(BUNDLE) not in sys.path:
        sys.path.insert(0, str(BUNDLE))
    from experiments.campaign import frozen, load
    from training.common import identity
    from training.data import load_prepared
    config = load(CAMPAIGN / "settings.json")
    manifest = frozen(config)
    if manifest["identity"] != CAMPAIGN_ID:
        raise ValueError("Campaign identity differs from the audited completed training")
    verified = []
    for name in config["runs"]:
        prepared = CAMPAIGN / "runs" / name / "prepared"
        inputs = load_prepared(prepared)
        train = prepared.parent / "train"
        if not (train / "result.json").exists():
            continue
        run, result = read(train / "run.json"), read(train / "result.json")
        if (run["experiment"] != inputs["identity"] or result["run"] != run["identity"]
                or identity({k: v for k, v in run.items() if k != "identity"}) != run["identity"]):
            raise ValueError("Training provenance mismatch: " + name)
        if not result.get("adapter_files"):
            raise ValueError("Missing adapter integrity record: " + name)
        if result["global_step"] != config["max_steps"]:
            raise ValueError("Training completion does not match the frozen step budget: " + name)
        for filename, digest in result["adapter_files"].items():
            if sha(train / "adapter" / filename) != digest:
                raise ValueError("Adapter checksum mismatch: " + name + "/" + filename)
        verified.append(name)
    if not {"mixed_control", "mixed_gentle"} <= set(verified):
        raise ValueError("The audited completed control and gentle runs must both be present")
    from experiments.artifacts import model_record
    model_record(config, "mixed_control")
    for path in (CAMPAIGN / "models").glob("*/artifact.json"):
        model_record(config, path.parent.name)
    for arm in ("base", "sft"):
        model = PROJECT / "nanbeige-sft-a100-v3/models" / (arm + "-Q8_0.gguf")
        if sha(model) != model.with_suffix(".sha256").read_text().strip():
            raise ValueError("Legacy model checksum mismatch: " + arm)
    print(json.dumps(dict(campaign=manifest["identity"], verified_completed_training=verified,
                          note="Original source, selections and completed adapters retained"), indent=2))
    return config


def doctor(args):
    require_vm()
    rental_gate(args)
    if not hasattr(os, "unshare"):
        raise RuntimeError("The host launcher needs Python 3.12+ with os.unshare")
    info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    rows = info.splitlines()
    if len(rows) != 1 or "a100" not in info.lower() or float(rows[0].split(",")[1]) < 75000:
        raise RuntimeError("Expected exactly one full A100 80GB; detected: " + info)
    if shutil.disk_usage("/content").free < 30 * 2**30:
        raise RuntimeError("Need at least 30 GiB free runtime space")
    for executable in ("git", "rclone", "tmux", "bwrap", "mount", "pivot_root"):
        if not shutil.which(executable):
            raise RuntimeError("Missing host tool: " + executable)
    print(info)
    command([TRAIN_PYTHON, "-c", "import torch,transformers,peft,bitsandbytes; "
             "assert torch.cuda.is_available(); print(torch.cuda.get_device_name()); "
             "assert 'a100' in torch.cuda.get_device_name().lower()"], env=environment())
    verify()


def harness(args):
    require_vm()
    rental_gate(args, 1)
    config = verify()
    from experiments import harness as h
    from experiments.campaign import stage
    from training.common import write_json
    if h.ready(config):
        print("Reusing the verified campaign harness")
        return
    if not args.agent_source:
        raise ValueError("Pass --agent-source /path/to/authorized/grc-agent/checkout")
    agent_source = Path(args.agent_source).resolve()
    command(["git", "-c", "safe.directory=" + str(agent_source), "-C", agent_source,
             "cat-file", "-e", AGENT_COMMIT + "^{commit}"], stdout=subprocess.DEVNULL)
    shutil.copy2(BUNDLE / "support/grc-bench-colab.zip", "/content/grc-bench-colab.zip")
    state = h.helpers(config)

    def machine():
        # A real VM replaces only the Colab-only host probe, never model/tool behavior.
        text = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
        return dict(gpu=text.strip(), host="Hyperstack VM", python=sys.version.split()[0])

    state["machine"] = machine
    state["gnuradio"] = state["ubuntu_container"]  # fail directly; never install a fallback
    stages = [("1_machine", "machine"), ("2_package", "package"), ("3_namespaces", "namespaces"),
              ("4_gnuradio", "gnuradio"), ("5_grc_agent", "grc_agent"),
              ("6_llama_cpp", "llama"), ("7_pins", "pins"), ("7b_episode_sandbox", "episode_sandbox")]
    with stage(config, "headless harness setup on VM", 0.75):
        for key, function in stages:
            if key == "5_grc_agent":
                target = state["host"](state["AGENT"])
                if not (target / ".git").exists():
                    # No credentials enter the root filesystem or saved logs.
                    command(["git", "-c", "safe.directory=" + str(agent_source), "clone", "--no-local",
                             "--no-checkout", agent_source, target])
            state["step"](key, function, state[function])
            if state["RESULT"]["steps"][key]["status"] != "ok":
                raise RuntimeError("Harness setup failed at " + key + "; inspect saved setup logs")
            if key == "1_machine":
                state["GPU"] = state["RESULT"]["steps"][key]
            if key == "4_gnuradio" and not state["UBUNTU"]:
                raise RuntimeError("Pinned Ubuntu harness failed; no conda fallback permitted for matched F/A evaluation")
        write_json(CAMPAIGN / "harness.json", dict(snapshot=sha(Path(config["bench"]) / "SNAPSHOT.json"),
                   environment=state["INNER_ENV"], setup_output=str(state["DRIVE_OUT"])))
    if not h.ready(config):
        raise RuntimeError("Installed harness failed its final identity check")
    backup(args)


def stage_arguments(action, run=None, smoke=False, mode=None):
    allowed = {"preflight", "train", "export", "evaluate", "report", "finalize", "recover"}
    if action not in allowed:
        raise ValueError("Unsupported stage")
    if action in {"preflight", "train", "export", "evaluate"} and run is None:
        raise ValueError("This stage requires --run")
    if action in {"report", "finalize"} and run is not None:
        raise ValueError("This stage does not take --run")
    if smoke and action != "train":
        raise ValueError("--smoke is for training; use evaluate --mode smoke")
    if mode and action != "evaluate":
        raise ValueError("--mode is only for evaluate")
    args = [str(TRAIN_PYTHON), "-u", "-m", "experiments.run", action, "--campaign", str(CAMPAIGN / "settings.json")]
    if run:
        if run not in {"mixed_control", "mixed_gentle", "qna_only", "traces_only", "base", "current", "final"}:
            raise ValueError("Optional recipes require a reviewed follow-up plan")
        args += ["--run", run]
    if smoke:
        args += ["--smoke"]
    if mode:
        args += ["--mode", mode]
    return args


def run_stage(args):
    require_vm()
    if (HOME / "sessions" / args.session / "fetch-in-progress.json").exists():
        raise RuntimeError("Input transfer is incomplete; rerun fetch and verify before any stage")
    arguments = stage_arguments(args.action, args.run, args.smoke, args.mode)
    verify()
    estimates = {"preflight": 0.25, "train": 0.25 if args.smoke else 3.2,
                 "export": 0.8, "evaluate": 0.5 if args.mode == "smoke" else 0.8 if args.mode == "screen" else 1.7,
                 "report": 0.1, "finalize": 0.1, "recover": 0.1}
    seconds = rental_gate(args, estimates[args.action])
    # Require a usable backup configuration before starting expensive work.
    rclone(args, "lsd", args.remote + "grc-finetune")
    logfile = HOME / "sessions" / args.session / "logs" / (args.action + "-" + str(time.time_ns()) + ".log")
    logfile.parent.mkdir(parents=True, exist_ok=True)
    failure = None
    with logfile.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(arguments, cwd=BUNDLE, env=environment(), stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        print("Stage started. Follow output with: tail -f", logfile, flush=True)
        try:
            deadline = time.monotonic() + max(1, seconds - 300)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(arguments, seconds)
                try:
                    code = process.wait(timeout=min(30, remaining))
                    break
                except subprocess.TimeoutExpired:
                    print(f"Stage still running; rental allowance {max(0, rental_remaining(rental(args))) / 3600:.2f} h. "
                          f"Log: {logfile}", flush=True)
            if code:
                failure = RuntimeError(f"Stage exited {code}; see {logfile}")
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            failure = RuntimeError("Stage interrupted; inspect verified checkpoints before resuming")
    try:
        backup(args)
    except Exception as error:
        raise RuntimeError("BACKUP FAILED. Keep the VM and its disks until results are recovered. " + str(error)) from error
    if failure:
        print(logfile.read_text(encoding="utf-8", errors="replace")[-6000:])
        raise failure
    print("Stage and backup complete. GPU billing continues until hibernation/deletion.")


def status(args):
    print("Campaign:", CAMPAIGN)
    for name in ("mixed_control", "mixed_gentle", "qna_only", "traces_only"):
        root = CAMPAIGN / "runs" / name
        print(name, json.dumps(dict(preflight=(root / "preflight.json").exists(),
              trained=(root / "train/result.json").exists(),
              exported=(CAMPAIGN / "models" / name / "artifact.json").exists(),
              evaluated=(CAMPAIGN / "evaluation" / name / "complete.json").exists())))
    timer = HOME / "sessions" / args.session / "rental.json"
    if timer.exists():
        print("Estimated rental allowance remaining (hours):", round(rental_remaining(read(timer)) / 3600, 2))
    print("Status does not query or control Hyperstack resources or billing.")


def overnight_queue():
    # Keep selection and final training behind human review. No optional arms.
    queue = [("export", "mixed_gentle", False, None),
             ("evaluate", "mixed_control", False, "smoke"),
             ("evaluate", "mixed_gentle", False, "smoke")]
    for name in ("qna_only", "traces_only"):
        queue += [("preflight", name, False, None), ("train", name, True, None),
                  ("train", name, False, None), ("export", name, False, None),
                  ("evaluate", name, False, "smoke")]
    queue += [("evaluate", name, False, "pilot") for name in ("base", "current", "mixed_control", "mixed_gentle")]
    queue += [("evaluate", name, False, "screen") for name in ("qna_only", "traces_only")]
    queue += [("report", None, False, None)]
    return queue


def stage_complete(action, name, smoke, mode):
    run = CAMPAIGN / "runs" / (name or "unused")
    if action == "preflight":
        path = run / "preflight.json"
        return path.exists() and read(path).get("passed") is True
    if action == "train":
        path = run / ("smoke" if smoke else "train") / "result.json"
        if not path.exists():
            return False
        result = read(path)
        return result.get("smoke_passed") is True if smoke else result.get("global_step") == 307
    if action == "export":
        return (CAMPAIGN / "models" / name / "artifact.json").is_file()
    if action == "evaluate":
        root = CAMPAIGN / "evaluation" / name
        if mode in ("screen", "pilot"):
            return (root / "complete.json").is_file() or (mode == "screen" and (root / "screen-complete.json").is_file())
        selection = read(CAMPAIGN / "shared/selection.json")
        return all((root / (tier + ".progress.json")).exists()
                   and selection[tier][0] in read(root / (tier + ".progress.json")) for tier in ("F", "A"))
    return False  # regenerate reports so current human grades are included


def overnight(args):
    require_vm()
    config = verify()
    from experiments.harness import ready
    if not ready(config):
        raise RuntimeError("Run doctor and harness successfully before starting the overnight queue")
    state_path = HOME / "sessions" / args.session / "overnight.json"
    rows = []
    for action, name, smoke, mode in overnight_queue():
        entry = dict(action=action, run=name, smoke=smoke, mode=mode, started_epoch=time.time())
        rows.append(entry)
        write(state_path, dict(stages=rows, status="running"))
        try:
            verify()
            if stage_complete(action, name, smoke, mode):
                entry["status"] = "existing completion retained"
                print("Retained:", entry, flush=True)
            else:
                stage_args = copy.copy(args)
                stage_args.action, stage_args.run = action, name
                stage_args.smoke, stage_args.mode = smoke, mode
                run_stage(stage_args)
                # A budget pause can exit cleanly without a completed result.
                if action != "report" and not stage_complete(action, name, smoke, mode):
                    raise RuntimeError("Stage paused or incomplete; queue stopped with saved progress")
                entry["status"] = "completed"
            write(state_path, dict(stages=rows, status="running"))
        except BaseException as error:
            entry.update(status="stopped", error=str(error), ended_epoch=time.time())
            write(state_path, dict(stages=rows, status="stopped", next_action="inspect logs; do not reset or delete the campaign"))
            try:
                backup(args)
            except Exception as backup_error:
                print("Final backup did not finish:", backup_error, flush=True)
            raise
    write(state_path, dict(stages=rows, status="complete; human Q&A grading pending"))
    backup(args)
    print("Queue complete. Review Q&A before selecting a final recipe. GPU billing is still active.")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", default="nanbeige-hs-01", type=valid_session)
    p.add_argument("--remote", default="qoherent-drive:")
    p.add_argument("--rclone-config", type=Path)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    sub.add_parser("status")
    sub.add_parser("verify")
    sub.add_parser("doctor")
    sub.add_parser("backup")
    night = sub.add_parser("overnight")
    night.add_argument("--execute", action="store_true", help="Run the queue; omission only prints it")
    start = sub.add_parser("rental-start")
    start.add_argument("--hours", type=float, default=70)
    start.add_argument("--limit-usd", type=float, default=100)
    start.add_argument("--hourly-usd", type=float, default=1.40672043)
    start.add_argument("--elapsed-hours", type=float, default=0)
    get = sub.add_parser("fetch")
    get.add_argument("--restore-session")
    setup = sub.add_parser("harness")
    setup.add_argument("--agent-source", type=Path, required=True)
    stage = sub.add_parser("stage")
    stage.add_argument("action", choices=("preflight", "train", "export", "evaluate", "report", "finalize", "recover"))
    stage.add_argument("--run")
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--mode", choices=("smoke", "screen", "pilot"))
    return p


def main():
    args = parser().parse_args()
    if args.command == "plan":
        print("No cloud resource will be created. Run one named stage at a time.")
        print("rental-start -> fetch -> doctor -> harness -> export gentle -> missing training -> evaluations -> report")
        print("US$120 credit reported; resource allowance US$100 / at most 70 h; no automatic North or optional runs.")
        return
    if args.command == "status":
        status(args)
        return
    if args.command == "overnight" and not args.execute:
        print(json.dumps([dict(action=a, run=r, smoke=s, mode=m) for a, r, s, m in overnight_queue()], indent=2))
        print("Plan only. Use --execute after the VM's doctor and harness smoke checks pass.")
        return
    require_vm()
    with exclusive(args.session):
        if args.command == "rental-start": start_rental(args)
        elif args.command == "fetch": fetch(args)
        elif args.command == "verify": verify()
        elif args.command == "doctor": doctor(args)
        elif args.command == "harness": harness(args)
        elif args.command == "stage": run_stage(args)
        elif args.command == "backup": backup(args)
        elif args.command == "overnight": overnight(args)


if __name__ == "__main__":
    main()
