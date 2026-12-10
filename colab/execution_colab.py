"""Colab helpers for the frozen base/SFT execution comparison."""
import ast
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
try:
    import runtime_support
except ModuleNotFoundError as error:
    if error.name != "runtime_support":
        raise
    from serve import runtime as runtime_support


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def extract(path, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if not (destination / info.filename).resolve().is_relative_to(destination):
                raise ValueError("Unsafe archive member")
            if info.external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError("Archive symlinks are not supported")
        archive.extractall(destination)


@contextlib.contextmanager
def heartbeat(label):
    stopped = threading.Event()
    def tick():
        while not stopped.wait(30):
            print(f"[{time.strftime('%H:%M:%S')}] Still running: {label}", flush=True)
    thread = threading.Thread(target=tick, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()


def setup(bundle, experiment, output):
    bundle, experiment, output = map(Path, (bundle, experiment, output))
    work = bundle / "frozen"
    record = json.loads((bundle / "BUNDLE.json").read_text())
    for name, digest in record["files"].items():
        if sha256(bundle / name) != digest:
            raise ValueError(f"Bundle changed: {name}")
    extract(bundle / "frozen-training.zip", work)
    # Keep the frozen training bytes unchanged: corrected runtime shell scripts
    # live outside that identity-checked tree. Retain its exact model/template.
    serving = bundle / "serving"
    serving.mkdir(exist_ok=True)
    shutil.copy2(work / "code/serve/models.json", serving / "models.json")
    shutil.copytree(work / "code/serve/templates", serving / "templates", dirs_exist_ok=True)
    for required in ("prepared/manifest.json", "prepared/evaluation.json", "comparison/comparison.json",
                     "models/base-Q8_0.gguf", "models/sft-Q8_0.gguf"):
        if not (experiment / required).is_file():
            raise FileNotFoundError(experiment / required)
    output.mkdir(parents=True, exist_ok=True)
    with heartbeat("installing pinned llama.cpp CUDA build"):
        runtime_support.install(serving, bundle / "llama", output / "llama-install.log")
    shutil.copy2(bundle / "grc-bench-colab.zip", "/content/grc-bench-colab.zip")
    # Reuse the maintained setup functions, without executing its generic model
    # evaluation cells. The function bodies are unchanged; run checks fail-fast.
    source = (bundle / "grcbench_colab_steps.py").read_text()
    source = source.split('\nE_NAME = ', 1)[0]
    tree = ast.parse(source)
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                         and isinstance(node.value.func, ast.Name) and node.value.func.id == "step")
                 and not (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "GPU"
                                                              for t in node.targets))]
    state = dict(DRIVE_FOLDER="grc-finetune", PACKAGE="grc-bench-colab.zip", GR_SETUP="ubuntu-26.04",
                 TIERS="F,A", LIMIT_K=0, LIMIT_F=10, LIMIT_A=6, JUDGE_IN_COLAB=False,
                 MODEL_STEPS=False, SERVER_URL="http://127.0.0.1:8181/v1", RESULTS_DIR=str(output / "setup"))
    exec(compile(tree, "grcbench_colab_setup", "exec"), state)
    state["INNER_ENV"]["TIKTOKEN_CACHE_DIR"] = str(state["CACHE"] / "tiktoken")
    steps = [("1_machine", "machine"), ("2_package", "package"), ("3_namespaces", "namespaces"),
             ("4_gnuradio", "gnuradio"), ("5_grc_agent", "grc_agent"),
             ("6_llama_cpp", "llama"), ("7_pins", "pins"), ("7b_episode_sandbox", "episode_sandbox")]
    marker = bundle / ".harness-ready.json"
    installed_snapshot = state["host"](state["PKG"]) / "SNAPSHOT.json"
    agent_head = state["host"](state["AGENT"]) / ".git/HEAD"
    cached = json.loads(marker.read_text()) if marker.exists() else None
    reusable = (cached is not None and installed_snapshot.is_file() and agent_head.is_file()
                and (state["host"](state["AGENT"]) / ".venv/bin/python").is_file()
                and cached["package_sha256"] == sha256(bundle / "grc-bench-colab.zip")
                and cached["snapshot_sha256"] == sha256(installed_snapshot)
                and agent_head.read_text().strip().startswith("6c98128"))
    if reusable:
        state["INNER_ENV"].update(cached["environment"])
        state["GPU"] = cached["gpu"]
        state["DRIVE_OUT"] = output / "setup" / ("reused-" + state["STAMP"])
        state["RESULT"]["reused_verified_harness"] = True
        print("Reusing this runtime's verified GNU Radio/headless-agent setup", flush=True)
    else:
        with heartbeat("GNU Radio and agent environment setup"):
            for key, function in steps:
                state["step"](key, function, state[function])
                if state["RESULT"]["steps"][key]["status"] != "ok":
                    raise RuntimeError(f"Setup failed at {key}; inspect the saved setup logs")
                if key == "1_machine":
                    state["GPU"] = state["RESULT"]["steps"][key]
        marker.write_text(json.dumps(dict(package_sha256=sha256(bundle / "grc-bench-colab.zip"),
                                         snapshot_sha256=sha256(installed_snapshot),
                                         environment=state["INNER_ENV"], gpu=state["GPU"])))
    state.update(bundle=bundle, experiment=experiment, output=output, frozen=work / "code", serving=serving)
    print("Environment ready. Next run the smoke cell.", flush=True)
    return state


def run(state, limit=0):
    experiment, output, bundle = (state[k] for k in ("experiment", "output", "bundle"))
    model_identity = {}
    for arm in ("base", "sft"):
        source = experiment / "models" / f"{arm}-Q8_0.gguf"
        expected = source.with_suffix(".sha256").read_text().strip()
        print(f"Checking {arm} model checksum", flush=True)
        if sha256(source) != expected:
            raise ValueError(f"Model checksum mismatch: {source}")
        model_identity[arm] = expected
    identity_path = output / "models.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != model_identity:
        raise ValueError("Models changed; choose a new output folder")
    identity_path.write_text(json.dumps(model_identity, indent=2))
    for arm in ("base", "sft"):
        local_model = bundle / "current-Q8_0.gguf"
        print(f"Copying {arm} model to runtime disk", flush=True)
        shutil.copy2(experiment / "models" / f"{arm}-Q8_0.gguf", local_model)
        if sha256(local_model) != model_identity[arm]:
            raise ValueError("Local model copy failed its checksum")
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        url = f"http://127.0.0.1:{port}/v1"
        env = dict(os.environ, LLAMA_CPP_DIR=str(bundle / "llama"), GGUF=str(local_model),
                   PORT=str(port), LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"enable_thinking":false}',
                   LD_LIBRARY_PATH=str(bundle / "llama") + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
        with (output / f"{arm}-server.log").open("a") as log:
            process = subprocess.Popen(["bash", str(state["serving"] / "run_local.sh"), "nanbeige42", "q8_0"],
                                       env=env, stdout=log, stderr=log)
            try:
                with heartbeat(f"loading {arm} model"):
                    for _ in range(600):
                        if process.poll() is not None:
                            log.flush()
                            tail = (output / f"{arm}-server.log").read_text(errors="replace")[-6000:]
                            raise RuntimeError(f"Server failed; inspect {arm}-server.log.\n{tail}")
                        try:
                            with urllib.request.urlopen(url.removesuffix("/v1") + "/health", timeout=2):
                                break
                        except (urllib.error.URLError, TimeoutError):
                            time.sleep(1)
                    else:
                        raise RuntimeError("Server did not become ready in ten minutes")
                for tier in ("F", "A"):
                    arguments = [str(state["AGENT"] / ".venv/bin/python"), "-u", str(bundle / "execution_eval.py"),
                                 "--code", str(state["frozen"]), "--bench", str(state["PKG"]),
                                 "--prepared", str(experiment / "prepared"),
                                 "--reference", str(experiment / "comparison"), "--output", str(output),
                                 "--arm", arm, "--tier", tier, "--base-url", url, "--limit", str(limit)]
                    with heartbeat(f"{arm} tier {tier}"):
                        code, _, _ = state["run_in"](shlex.join(arguments), "execution",
                                                     name=f"execution_{arm}_{tier}", show=1000)
                    state["save"]()
                    if code:
                        raise RuntimeError(f"{arm} tier {tier} failed. Logs saved; completed tasks can resume.")
            finally:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    summarize(output)


def summarize(output):
    output = Path(output)
    lines = ["# Nanbeige development execution pilot", "",
             "One attempt per selected task and model; this is not the final benchmark.", "",
             "| Tier | Model | Passed | Cap failures | Invalid tool calls | Seconds |",
             "|---|---|---:|---:|---:|---:|"]
    for tier in ("F", "A"):
        for arm in ("base", "sft"):
            path = output / arm / f"{tier}.json"
            if not path.exists():
                lines.append(f"| {tier} | {arm} | pending (smoke or incomplete) | | | |")
                continue
            result = json.loads(path.read_text())
            lines.append(f"| {tier} | {arm} | {result['passed']}/{result['tasks']} | {result['caps']} | "
                         f"{result['invalid_tool_calls']} | {result['seconds']:.1f} |")
    text = "\n".join(lines) + "\n"
    (output / "report.md").write_text(text)
    print(text)
