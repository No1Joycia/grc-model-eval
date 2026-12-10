"""Stream subprocess output into notebooks and retain logs outside the notebook UI."""
import argparse
import html
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time


def read_status(drive, action):
    path = Path(drive) / "status" / f"{action}.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def gpu_snapshot():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                timeout=3, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def status_html(drive, action):
    state = read_status(drive, action)
    escape = lambda value: html.escape(str(value))
    step = state.get("step", 0)
    total = state.get("total_steps")
    percent = state.get("percent", 0)
    rows = [("Phase", state.get("phase", "starting")),
            ("Progress", f"{step}/{total} steps ({percent:.1f}%)" if total else "Not in the training loop yet"),
            ("Details", state.get("message", "Waiting for subprocess output")),
            ("Last complete checkpoint", state.get("checkpoint", "None saved yet")),
            ("Last update (UTC)", state.get("updated_at", "Waiting"))]
    body = "".join(f"<tr><th style='text-align:left;padding:4px 12px 4px 0'>{escape(k)}</th>"
                   f"<td>{escape(v)}</td></tr>" for k, v in rows)
    return (f"<div style='padding:12px;border:1px solid #aaa;border-radius:8px'>"
            f"<b>{escape(action)}</b><br><progress max='100' value='{float(percent)}' "
            f"style='width:100%'></progress><table>{body}</table></div>")


def stream_command(command, log_path, *, env=None, cwd=None, on_tick=None, heartbeat=30):
    """Drain both child streams, print even in a non-TTY notebook, and propagate failures."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if env:
        environment.update(env)
    process = subprocess.Popen(command, cwd=cwd, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1,
                               start_new_session=os.name == "posix")
    lines = queue.Queue()

    def collect():
        try:
            for line in process.stdout:
                lines.put(line)
        finally:
            process.stdout.close()
            lines.put(None)

    reader = threading.Thread(target=collect, daemon=True)
    reader.start()
    started = last_heartbeat = time.monotonic()
    last_tick = 0
    with log_path.open("a", encoding="utf-8") as log:
        def emit(line):
            print(line, end="", flush=True)
            log.write(line)
            log.flush()

        emit(f"Launching process {process.pid}. Log: {log_path}\n")
        try:
            while True:
                try:
                    line = lines.get(timeout=1)
                except queue.Empty:
                    line = ""
                if line is None:
                    break
                if line:
                    emit(line)
                now = time.monotonic()
                if on_tick and now - last_tick >= 5:
                    on_tick()
                    last_tick = now
                if now - last_heartbeat >= heartbeat:
                    emit(f"[heartbeat] Process {process.pid} still running; "
                         f"elapsed {(now - started) / 60:.1f} min.\n")
                    emit(f"[GPU: name, utilization %, used MiB, total MiB] {gpu_snapshot()}\n")
                    last_heartbeat = now
            returncode = process.wait()
        except BaseException:
            if process.poll() is None:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGINT)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait()
            emit("Process interrupted. Resume uses the last complete checkpoint.\n")
            raise
        finally:
            reader.join(timeout=2)
            if on_tick:
                on_tick()
        emit(f"Process exited with code {returncode}.\n")
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def run_step(action, work, drive, python=sys.executable, on_tick=None, profile=None):
    work, drive = Path(work), Path(drive)
    command = [str(python), "-u", str(work / "code/training/colab.py"), action,
               "--work", str(work), "--drive", str(drive)]
    if profile:
        command += ["--profile", profile]
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    stream_command(command, drive / "logs" / f"{action}-{stamp}.log", on_tick=on_tick)


def show_status(drive):
    drive = Path(drive)
    print(f"Experiment: {drive}")
    for action in ("smoke", "train"):
        result = drive / action / "result.json"
        state = read_status(drive, action)
        print(f"{action}: {'COMPLETED' if result.is_file() else state.get('phase', 'not started')}")
        if state:
            print(json.dumps(state, indent=2))
        directory = drive / action
        checkpoints = sorted(directory.glob("checkpoint-*"),
                             key=lambda p: int(p.name.split("-")[-1]), reverse=True)
        for checkpoint in checkpoints:
            marker = checkpoint / "complete.json"
            print(f"  {checkpoint.name}: {'completion marker present' if marker.is_file() else 'incomplete'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True)
    show_status(parser.parse_args().drive)
