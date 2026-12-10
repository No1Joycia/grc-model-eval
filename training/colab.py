"""Standard-library Colab orchestration. Training executes in isolated Python 3.11."""
import argparse
import hashlib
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
import zipfile


def extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or member.external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError(f"Unsafe zip member: {member.filename}")
        handle.extractall(destination)


def main(work, drive, action, profile=None):
    work, drive = Path(work).resolve(), Path(drive).resolve()
    root = Path(__file__).resolve().parents[1]
    python = work / "venv/bin/python"
    environment = dict(os.environ, PYTHONPATH=str(root), TOKENIZERS_PARALLELISM="false",
                       HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")

    print(f"Starting {action}. Persistent experiment: {drive}", flush=True)

    def run(*arguments):
        subprocess.run([str(python), "-u", *map(str, arguments)], cwd=root, env=environment, check=True)

    prepared = drive / "prepared"
    preflight = drive / "preflight.json"
    if action == "setup":
        uv = shutil.which("uv")
        if uv is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "uv==0.12.21"], check=True)
            uv = shutil.which("uv")
        if not python.is_file():
            print("Creating Python 3.11 environment on this temporary Colab machine", flush=True)
            subprocess.run([uv, "venv", "--python", "3.11", str(work / "venv")], check=True)
        print("Installing or verifying pinned packages; this repeats on a new runtime", flush=True)
        subprocess.run([uv, "pip", "install", "--python", str(python), "-r", str(root / "training/requirements.txt")], check=True)
        run("-c", "import torch; assert torch.cuda.is_available(), 'Connect a GPU runtime'; "
            "print(torch.cuda.get_device_name()); print('GPU memory GiB', torch.cuda.get_device_properties(0).total_memory / 2**30)")
    elif action == "prepare":
        if prepared.exists():
            run("-c", "from training.data import load_prepared; from training.common import configuration; "
                f"manifest=load_prepared({str(prepared)!r}); "
                f"assert manifest['config'] == configuration({profile!r}), 'Profile changed; use a new experiment'; "
                "print(manifest['counts'])")
            return
        dataset = work / "dataset"
        extract(work / "qoherent_v3.zip", dataset)
        temporary = work / "prepared"
        arguments = ["-m", "training.data", "--dataset", dataset / "qoherent_v3", "--bench", work / "grc-bench", "--output", temporary]
        if profile:
            arguments += ["--profile", profile]
        run(*arguments)
        transfer = drive / "prepared.partial"
        if transfer.exists():
            raise FileExistsError(f"Previous incomplete copy at {transfer}. Remove that copy, then rerun this cell.")
        shutil.copytree(temporary, transfer)
        transfer.rename(prepared)
    elif action == "preflight":
        if preflight.exists():
            run("-c", f"import json; print(json.load(open({str(preflight)!r})))")
        else:
            run("-m", "training.preflight", "--prepared", prepared, "--output", preflight)
    elif action in ("smoke", "train"):
        output = drive / action
        if (output / "result.json").exists():
            if action == "smoke":
                if not json.loads((output / "result.json").read_text())["smoke_passed"]:
                    raise RuntimeError("The previous smoke run failed its training-loss check")
            print(f"Completed run already exists: {output}")
            return
        if action == "train":
            smoke = drive / "smoke/result.json"
            if not smoke.is_file() or not json.loads(smoke.read_text())["smoke_passed"]:
                raise RuntimeError("Run and pass the smoke cell before starting the main run")
        arguments = ["-m", "training.train", "--prepared", prepared, "--preflight", preflight, "--output", output]
        if output.exists():
            arguments.append("--resume")
            print(f"Existing {action} directory found. Resuming only from a verified complete checkpoint.", flush=True)
        if action == "smoke":
            arguments += ["--smoke-steps", "12"]
        run(*arguments)
    elif action == "export":
        run("-m", "training.export", "--prepared", prepared, "--run", drive / "train", "--output", work / "merged")
    elif action == "convert":
        llama = work / "llama"
        conversion_environment = dict(environment, VARIANT="cuda", LLAMA_CPP_DIR=str(llama), QUANTS="Q8_0",
                                      PATH=str(work / "venv/bin") + os.pathsep + os.environ["PATH"],
                                      LD_LIBRARY_PATH=str(llama) + ":/usr/lib/wsl/lib")
        subprocess.run(["bash", str(root / "serve/install_llamacpp.sh")], cwd=root,
                       env=conversion_environment, check=True)
        subprocess.run(["bash", str(root / "convert/setup.sh")], cwd=root,
                       env=conversion_environment, check=True)
        for arm in ("base", "sft"):
            destination = drive / "models" / f"{arm}-Q8_0.gguf"
            if destination.exists():
                checksum_path = destination.with_suffix(".sha256")
                if not checksum_path.is_file():
                    raise ValueError(f"Converted model has no completion checksum: {destination}")
                with destination.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if digest != checksum_path.read_text().strip():
                    raise ValueError(f"Converted model checksum mismatch: {destination}")
                print(f"Verified converted artifact: {destination}", flush=True)
                continue
            if arm == "base":
                source = json.loads((prepared / "manifest.json").read_text())["config"]["model"]
                script = ("from huggingface_hub import snapshot_download; "
                          f"print(snapshot_download({source['hf_repo']!r}, revision={source['revision']!r}))")
                source_path = subprocess.check_output([str(python), "-c", script], text=True).strip().splitlines()[-1]
            else:
                source_path = str(work / "merged")
            target = work / "converted" / arm
            subprocess.run(["bash", str(root / "convert/to_gguf.sh"), source_path, str(target), "Nanbeige"],
                           cwd=root, env=conversion_environment, check=True)
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix(".partial")
            shutil.copy2(target / "Nanbeige-Q8_0.gguf", partial)
            with partial.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            partial.rename(destination)
            destination.with_suffix(".sha256").write_text(digest + "\n")
            print(f"Saved {arm} Q8_0 model: {destination}", flush=True)
    elif action == "knowledge":
        subprocess.run([shutil.which("uv"), "pip", "install", "--python", str(python),
                        "-r", str(root / "training/evaluation-requirements.txt"),
                        "-c", str(root / "training/requirements.txt")], check=True)
        for arm in ("base", "sft"):
            comparison = drive / "comparison"
            if (comparison / arm / "K.json").exists():
                print(f"Completed knowledge evaluation exists for {arm}")
                continue
            model_path = work / "knowledge-model.gguf"
            shutil.copy2(drive / "models" / f"{arm}-Q8_0.gguf", model_path)
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
            llama = work / "llama"
            server_environment = dict(environment, LLAMA_CPP_DIR=str(llama), GGUF=str(model_path),
                                      PORT=str(port), LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"enable_thinking":false}',
                                      PATH=str(work / "venv/bin") + os.pathsep + os.environ["PATH"],
                                      LD_LIBRARY_PATH=str(llama) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
            base_url = f"http://127.0.0.1:{port}/v1"
            with (drive / f"knowledge-{arm}-server.log").open("w") as log:
                process = subprocess.Popen(["bash", str(root / "serve/run_local.sh"), "nanbeige42", "q8_0"],
                                           cwd=root, env=server_environment, stdout=log, stderr=log)
                try:
                    for _ in range(600):
                        if process.poll() is not None:
                            raise RuntimeError(f"Model server failed. Inspect knowledge-{arm}-server.log")
                        try:
                            with urllib.request.urlopen(base_url.removesuffix("/v1") + "/health", timeout=2):
                                break
                        except (urllib.error.URLError, TimeoutError):
                            time.sleep(1)
                    else:
                        raise RuntimeError("Model server did not become ready within ten minutes")
                    run("-m", "training.evaluate", "run", "--prepared", prepared, "--output", comparison,
                        "--arm", arm, "--tier", "K", "--base-url", base_url, "--model", "nanbeige42")
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    else:
        raise ValueError(action)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "prepare", "preflight", "smoke", "train", "export", "convert", "knowledge"])
    parser.add_argument("--work", default="/content/grc-finetune")
    parser.add_argument("--drive", required=True)
    parser.add_argument("--profile", choices=["a100"])
    args = parser.parse_args()
    main(args.work, args.drive, args.action, args.profile)
