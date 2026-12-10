"""Shared, dependency-free diagnostics for Colab llama.cpp installation."""
import os
from pathlib import Path
import re
import subprocess


def environment(directory, base=None):
    env = dict(os.environ if base is None else base)
    directory = str(Path(directory))
    env.update(VARIANT="cuda", LLAMA_CPP_DIR=directory)
    env["LD_LIBRARY_PATH"] = directory + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def install(serving, directory, log_path, require_a100=True):
    """Check hardware early and preserve actual command diagnostics on Drive."""
    serving, directory, log_path = map(Path, (serving, directory, log_path))
    for name in ("pinned.sh", "install_llamacpp.sh", "run_local.sh"):
        if b"\r" in (serving / name).read_bytes():
            raise RuntimeError(f"{name} has Windows line endings; reopen the updated notebook/ZIP")
    if require_a100:
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError("Connect an A100 GPU runtime in Colab Pro before setup") from error
        if gpu.returncode or "a100" not in gpu.stdout.lower():
            raise RuntimeError(f"This evaluation requires A100; detected {gpu.stdout.strip() or gpu.stderr.strip() or 'no GPU'}")
        print("GPU:", gpu.stdout.strip(), flush=True)
    env = environment(directory)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        result = subprocess.run(["bash", str(serving / "install_llamacpp.sh")], env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-6000:]
    print(tail, flush=True)
    if result.returncode:
        raise RuntimeError(f"llama.cpp installation failed (exit {result.returncode}); see {log_path}\n{tail}")
    if require_a100:
        devices = subprocess.run([str(directory / "llama-server"), "--list-devices"], env=env,
                                 capture_output=True, text=True, timeout=60)
        device_text = devices.stdout + devices.stderr
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\nCUDA device check:\n" + device_text)
        if devices.returncode or not re.search(r"CUDA\d+:", device_text):
            raise RuntimeError(f"llama.cpp cannot use a CUDA device; check driver/shared libraries.\n{device_text}")
        print(device_text.strip(), flush=True)
    return env
