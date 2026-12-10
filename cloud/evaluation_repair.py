"""Evaluation-only continuation with a new identity and unchanged model artifacts.

Use Python 3.12 as root on the existing VM. Initialization never starts a GPU job.
The original campaign, source ZIP, results, weights and budget are retained.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import runner

ORIGINAL = runner.CAMPAIGN
OUTPUT = ORIGINAL.with_name("nanbeige-recipes-v1-eval-repair-v1")
WORK = Path("/content/nanbeige-evaluation-repair-v1")
SESSION = "nanbeige-hs-eval-repair-01"
PARENT_SESSION = "nanbeige-hs-01"
ROOTFS_PACKAGE = Path("/opt/u2604/root/grc-bench-colab")


def package_manifest():
    here = Path(__file__).resolve().parent
    record = runner.read(here / "REPAIR.json")
    if record["source_bundle_sha256"] != runner.SOURCE_SHA:
        raise ValueError("Repair targets a different training bundle")
    for name, sha in record["files"].items():
        if runner.sha(here / name) != sha:
            raise ValueError("Repair package changed: " + name)
    return here, record


def extract_benchmark(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if (not member.filename.startswith("grc-bench-colab/")
                    or not (target / member.filename).resolve().is_relative_to(target.resolve())
                    or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError("Unsafe repair archive")
        z.extractall(target)
    root = target / "grc-bench-colab"
    # Python's ZIP extractor does not restore POSIX executable permissions.
    # Match the original Colab package() setup for the benchmark CLI.
    (root / "gb").chmod(0o755)
    manifest = runner.read(root / "SNAPSHOT.json")
    for name, sha in manifest["files"].items():
        if runner.sha(root / name) != sha:
            raise ValueError("Repaired benchmark checksum mismatch: " + name)
    return root


def copy_artifact(source, destination):
    # Only immutable weight/checkpoint bytes share storage. Mutable metadata,
    # ledgers and configuration files get independent copies.
    if Path(source).suffix in {".gguf", ".safetensors", ".bin", ".pt"}:
        os.link(source, destination)
        return destination
    return shutil.copy2(source, destination)


def initialize():
    here, repair = package_manifest()
    if OUTPUT.exists():
        raise RuntimeError("Derived campaign already exists; use preflight/execute, never initialize twice")
    if (ORIGINAL / "active-stage.lock").exists():
        raise RuntimeError("Original campaign is still active or needs recovery")
    with runner.exclusive(PARENT_SESSION):
        config = runner.verify()
        from experiments.campaign import frozen
        from training.common import identity
        parent = frozen(config)
        if runner.read(ORIGINAL / "shared/selection.json") != runner.read(here / "frozen-selection.json"):
            raise ValueError("Repair selection differs from the original frozen selection")
        if runner.sha(Path(config["bench"]) / "SNAPSHOT.json") != repair["parent_benchmark_snapshot_sha256"]:
            raise ValueError("Repair parent benchmark does not match the trained campaign")
        host_bench = extract_benchmark(here / "grc-bench-eval-repair-v1.zip", WORK)
        # Reject the entire selection before changing the installed harness.
        cpu_preflight(host_bench, ORIGINAL / "shared/selection.json")
        old = ROOTFS_PACKAGE.with_name("grc-bench-colab-pre-eval-repair-v1")
        staged = ROOTFS_PACKAGE.with_name("grc-bench-eval-repair-staged")
        if old.exists() or staged.exists():
            raise RuntimeError("A previous runtime backup/staging directory exists; inspect before continuing")
        if runner.sha(ROOTFS_PACKAGE / "SNAPSHOT.json") != repair["parent_benchmark_snapshot_sha256"]:
            raise ValueError("Installed runtime is not the expected parent snapshot")
        ignored = {"evaluation", "evaluation-logs", "review", "comparison.json", "report.md",
                   "harness.json", "harness-setup", "notebook-logs"}
        def ignore(directory, names):
            return [n for n in names if (Path(directory) == ORIGINAL and n in ignored)
                    or n.startswith("checkpoint-") or n == "active-stage.lock"]
        shutil.copytree(ORIGINAL, OUTPUT, ignore=ignore, copy_function=copy_artifact)
        config.update(output=str(OUTPUT), bench=str(host_bench))
        derived = {k: v for k, v in parent.items() if k != "identity"}
        derived.update(config=config, benchmark_snapshot_sha256=repair["benchmark_snapshot_sha256"],
                       evaluation_repair=dict(parent_campaign=parent["identity"],
                                              repair_manifest_sha256=runner.sha(here / "REPAIR.json"),
                                              policy="evaluation only; inherited training and active-stage ledger"))
        derived["identity"] = identity(derived)
        runner.write(OUTPUT / "settings.json", config)
        runner.write(OUTPUT / "campaign.json", derived)
        runner.write(OUTPUT / "evaluation-repair.json", derived["evaluation_repair"])
        shutil.copytree(host_bench, staged)
        ROOTFS_PACKAGE.rename(old)
        staged.rename(ROOTFS_PACKAGE)
        harness = runner.read(ORIGINAL / "harness.json")
        harness.update(snapshot=repair["benchmark_snapshot_sha256"], evaluation_repair=derived["evaluation_repair"])
        runner.write(OUTPUT / "harness.json", harness)
        rental = runner.read(runner.HOME / "sessions" / PARENT_SESSION / "rental.json")
        rental["note"] += " Inherited without resetting start time for evaluation-only repair."
        runner.write(runner.HOME / "sessions" / SESSION / "rental.json", rental)
    print("Initialized evaluation-only continuation. No GPU job started.")


def cpu_preflight(bench, selection):
    env = dict(os.environ, PYTHONPATH=str(bench / "src"), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-m", "grcbench.common.dev_preflight", "--selection", str(selection)],
                   env=env, check=True)


def configure_runner():
    package_manifest()
    record = runner.read(OUTPUT / "campaign.json")
    if record.get("evaluation_repair", {}).get("parent_campaign") != runner.CAMPAIGN_ID:
        raise ValueError("Unexpected parent campaign identity")
    runner.CAMPAIGN, runner.CAMPAIGN_ID = OUTPUT, record["identity"]


def preflight():
    config = runner.verify()
    cpu_preflight(Path(config["bench"]), OUTPUT / "shared/selection.json")
    from experiments.harness import helpers, ready
    if not ready(config):
        raise RuntimeError("Derived runtime identity does not match the campaign")
    state = helpers(config)
    state["INNER_ENV"].update(runner.read(OUTPUT / "harness.json")["environment"])
    state["DRIVE_OUT"] = OUTPUT / "repair-preflight-logs" / state["STAMP"]
    state["GPU"] = {}
    import shlex
    command = shlex.join([str(state["AGENT"] / ".venv/bin/python"), "-m", "grcbench.common.dev_preflight",
                          "--selection", str(OUTPUT / "shared/selection.json")])
    code, text, _ = state["run_in"](command, "repair_preflight", name="all-selected-dev-tasks",
                                    env={"PYTHONPATH": str(state["PKG"] / "src")})
    state["save"]()
    if code:
        raise RuntimeError("Installed runtime task preflight failed: " + "\n".join(text[-30:]))
    marker = OUTPUT / "evaluation-preflight.json"
    snapshot = runner.sha(Path(config["bench"]) / "SNAPSHOT.json")
    previous = runner.read(marker) if marker.exists() else {}
    if not previous.get("runtime_checks_passed") or previous.get("snapshot_sha256") != snapshot:
        code, text, _ = state["run_in"](
            "cd /root/grc-bench-colab && ./gb env && ./gb tier-a smoke --no-probe --no-report",
            "repair_runtime_checks", name="pins-and-golden-replays", show=100)
        state["save"]()
        if code:
            raise RuntimeError("Repaired harness pins/golden replays failed: " + "\n".join(text[-30:]))
    runner.write(marker, dict(passed=True, runtime_checks_passed=True,
                 selection_sha256=runner.sha(OUTPUT / "shared/selection.json"),
                 snapshot_sha256=snapshot))


def queue():
    return [("evaluate", name, False, "pilot") for name in ("base", "current", "mixed_control", "mixed_gentle")] + [
        ("evaluate", name, False, "screen") for name in ("qna_only", "traces_only")] + [("report", None, False, None)]


def prepare_scratch():
    """Hibernation discards ephemeral caches; recreate their original bind path."""
    disk = Path("/ephemeral")
    source = disk / "qoherent"
    target = Path("/content/nanbeige-campaign-work")
    if not disk.is_dir() or disk.stat().st_dev == Path("/").stat().st_dev:
        raise RuntimeError("Expected the Hyperstack ephemeral disk mounted at /ephemeral")
    source.mkdir(exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    if not os.path.samefile(source, target):
        if target.stat().st_dev != Path("/").stat().st_dev or any(p.is_file() or p.is_symlink() for p in target.rglob("*")):
            raise RuntimeError("Unexpected populated/mounted scratch path; inspect before mounting")
        subprocess.run(["mount", "--bind", str(source), str(target)], check=True)
    if shutil.disk_usage(target).free < 15 * 2**30:
        raise RuntimeError("Need 15 GiB free scratch space for serving")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("initialize", "preflight", "execute", "backup", "status"))
    a = p.parse_args()
    runner.require_vm()
    if a.command == "initialize":
        initialize()
        return
    configure_runner()
    args = argparse.Namespace(session=SESSION, remote="qoherent-drive:",
                             rclone_config=Path("/home/ubuntu/.config/rclone/rclone.conf"), execute=True)
    if a.command == "status":
        runner.status(args)
        return
    if a.command == "preflight":
        with runner.exclusive(SESSION):
            preflight()
        return
    if a.command == "backup":
        with runner.exclusive(SESSION):
            runner.backup(args)
        return
    # All models are reused; no training, conversion, finalization or hibernation.
    with runner.exclusive(SESSION):
        preflight()
        prepare_scratch()
        runner.backup(args)
        original_stage = runner.run_stage
        def guarded_stage(stage_args):
            if stage_args.action not in {"evaluate", "report"}:
                raise ValueError("Evaluation repair forbids training/export/finalization")
            if stage_args.action == "evaluate":
                preflight()
            return original_stage(stage_args)
        runner.run_stage = guarded_stage
        runner.overnight_queue = queue
        runner.overnight(args)


if __name__ == "__main__":
    main()
