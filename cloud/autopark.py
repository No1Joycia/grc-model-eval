"""Opt-in Hyperstack hibernation; credentials stay outside campaign backups."""
import argparse
import getpass
import json
import os
from pathlib import Path
import socket
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request

import runner

API = "https://infrahub-api.nexgencloud.com/v1/core/virtual-machines"
SECRET = Path("/etc/qoherent/hyperstack.json")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("Refused API redirect; credentials were not forwarded")


def api(key, suffix=""):
    request = urllib.request.Request(API + suffix, headers={"api_key": key})
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Hyperstack API returned HTTP {error.code}; response body withheld") from None
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError("Hyperstack API connection failed") from None
    if data.get("status") is False:
        raise RuntimeError("Hyperstack API rejected the request; response body withheld")
    return data


def machine_id():
    return Path("/etc/machine-id").read_text().strip()


def validate_vm(record, instance):
    if record["machine_id"] != machine_id():
        raise RuntimeError("Hibernation configuration belongs to another VM")
    if (str(instance.get("id")) != str(record["vm_id"])
            or instance.get("name") != record["name"]):
        raise RuntimeError("Hyperstack VM identity mismatch; refusing hibernation")
    if instance.get("status") not in {"ACTIVE", "HIBERNATING", "HIBERNATED"}:
        raise RuntimeError("Unexpected VM state: " + str(instance.get("status")))
    return instance


def credentials():
    info = SECRET.stat()
    if info.st_uid != 0 or stat.S_IMODE(info.st_mode) != 0o600 or SECRET.is_symlink():
        raise RuntimeError("Hyperstack credential file must be root-owned, mode 600, and not a symlink")
    return runner.read(SECRET)


def check(record=None):
    record = credentials() if record is None else record
    instance = api(record["api_key"], "/" + str(record["vm_id"]))["instance"]
    validate_vm(record, instance)
    print(json.dumps({"vm_id": record["vm_id"], "name": record["name"],
                      "status": instance["status"], "retain_ip": False}), flush=True)
    return record, instance


def configure(args):
    if SECRET.exists():
        raise RuntimeError("Configuration already exists; use check rather than replacing credentials")
    key = getpass.getpass("Hyperstack API key (hidden; never paste it into chat): ").strip()
    if not key:
        raise ValueError("Empty API key")
    instances = api(key)["instances"]
    matches = [vm for vm in instances if vm.get("name") == socket.gethostname()
               and vm.get("floating_ip") == args.expected_ip]
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one VM matching this hostname and supplied public IP")
    vm = matches[0]
    record = dict(api_key=key, vm_id=vm["id"], name=vm["name"], machine_id=machine_id())
    check(record)
    SECRET.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(SECRET, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(record, handle)
        handle.flush()
        os.fsync(handle.fileno())
    print("Configured. No job started and no hibernation requested.", flush=True)


def assert_persistent(paths):
    root_device = Path("/").stat().st_dev
    for root in paths:
        root = Path(root)
        if not root.is_dir() or root.is_symlink() or root.stat().st_dev != root_device:
            raise RuntimeError("Required output is not on persistent root storage: " + str(root))
        for directory, dirs, files in os.walk(root):
            for name in dirs + files:
                path = Path(directory) / name
                if path.is_symlink() or path.stat().st_dev != root_device:
                    raise RuntimeError("Required output uses external storage: " + str(path))


def finish(args):
    record, instance = check()
    if instance["status"] in {"HIBERNATING", "HIBERNATED"}:
        print("VM is already hibernating/hibernated; no duplicate request")
        return
    local = runner.HOME / "sessions" / args.session
    # runner.py owns its own exclusive lock, so do not hold it while invoking
    # backup in a child. Acquire it again before the hibernation request.
    assert_persistent([runner.CAMPAIGN, local])
    saved_logs = local / "validation-logs"
    saved_logs.mkdir(exist_ok=True)
    for logfile in Path("/home/ubuntu").glob("qoherent-*.log"):
        if logfile.is_file() and not logfile.is_symlink():
            shutil.copy2(logfile, saved_logs / logfile.name)
    state = dict(started_epoch=time.time(), vm_id=record["vm_id"], status="backing up")
    runner.write(local / "hibernation.json", state)
    backup_ok = False
    for attempt in range(1, 4):
        process = subprocess.Popen([str(runner.BOOT_PYTHON), str(Path(__file__).with_name("runner.py")),
                                    "--session", args.session, "--rclone-config", str(args.rclone_config),
                                    "backup"], start_new_session=True)
        try:
            backup_ok = process.wait(timeout=900) == 0
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if backup_ok:
            break
        print(f"Backup attempt {attempt}/3 failed; persistent root remains intact", flush=True)
        if attempt < 3:
            time.sleep(15)
    with runner.exclusive(args.session):
        # All irreplaceable checkpoints/results/logs must survive hibernation,
        # including when Drive is unavailable. Scratch/cache alone is ephemeral.
        assert_persistent([runner.CAMPAIGN, local])
        state.update(backup_verified=backup_ok,
                     status="requesting hibernation" if backup_ok else "backup recovery required; requesting hibernation",
                     ephemeral="Only reproducible model caches and conversion scratch may be discarded")
        runner.write(local / "hibernation.json", state)
        os.sync()
        # Recheck the exact VM immediately before the sole mutating API call.
        _, instance = check(record)
        if instance["status"] == "ACTIVE":
            api(record["api_key"], "/" + str(record["vm_id"]) + "/hibernate?retain_ip=false")
        state.update(status="hibernation request accepted", requested_epoch=time.time())
        runner.write(local / "hibernation.json", state)
        os.sync()
        print("HIBERNATION REQUEST ACCEPTED. Public IP will be released. Root disk is retained.", flush=True)
        # Hibernation may terminate this process before another poll is possible.
        print("Verify HIBERNATED in the Hyperstack dashboard; API acceptance is not final state confirmation.", flush=True)


def watch(args):
    check()
    print("Watching existing validation only; no training will be started", flush=True)
    while subprocess.run(["runuser", "-u", "ubuntu", "--", "tmux", "has-session", "-t", args.tmux_session],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        time.sleep(10)
    print("Validation session ended; backup/hibernation follows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="nanbeige-hs-01", type=runner.valid_session)
    parser.add_argument("--rclone-config", type=Path, default=Path("/home/ubuntu/.config/rclone/rclone.conf"))
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("configure")
    setup.add_argument("--expected-ip", required=True)
    sub.add_parser("check")
    sub.add_parser("finish")
    watcher = sub.add_parser("watch")
    watcher.add_argument("--tmux-session", default="qoherent-smoke")
    args = parser.parse_args()
    runner.require_vm()
    if args.command == "configure":
        configure(args)
    elif args.command == "check":
        check()
    elif args.command == "watch":
        watch(args)
    else:
        finish(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("AUTOPARK ERROR:", str(error), file=sys.stderr, flush=True)
        sys.exit(1)
