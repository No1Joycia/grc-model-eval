"""Notebook setup and streamed execution; no training starts during setup."""
import os
from pathlib import Path
import subprocess
import sys

from training.common import ROOT, read_json, sha256, write_json
from training.colab import extract


def setup(bundle, campaign_name="nanbeige-recipes-v1", drive_root="/content/drive/MyDrive/grc-finetune"):
    bundle = Path(bundle)
    record = read_json(bundle / "BUNDLE.json")
    for name, digest in record["files"].items():
        if sha256(bundle / name) != digest:
            raise ValueError(f"Upload bundle checksum failed: {name}")
    dataset = bundle / "dataset"
    if not (dataset / "qoherent_v3/manifest.json").exists():
        extract(bundle / "qoherent_v3.zip", dataset)
    environment = Path("/content/nanbeige-campaign-venv")
    python = environment / "bin/python"
    if not python.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "uv==0.12.21"], check=True)
        subprocess.run(["uv", "venv", "--python", "3.11", str(environment)], check=True)
    subprocess.run(["uv", "pip", "install", "--python", str(python), "-r", str(ROOT / "training/requirements.txt")], check=True)
    subprocess.run([str(python), "-c", "import torch; assert torch.cuda.is_available(); "
                    "assert 'a100' in torch.cuda.get_device_name().lower(), 'Select A100 in Colab Pro'; "
                    "print(torch.cuda.get_device_name())"], check=True)
    config = read_json(ROOT / "experiments/default_campaign.json")
    config.update(name=campaign_name, output=str(Path(drive_root) / "campaigns" / campaign_name),
                  dataset=str(dataset / "qoherent_v3"), bench=str(bundle / "grc-bench"),
                  legacy_experiment=str(Path(drive_root) / "nanbeige-sft-a100-v3"))
    path = Path(config["output"]) / "settings.json"
    if path.exists():
        # Settings are owned by the user; preserve their staged campaign choices.
        existing = read_json(path)
        if any(existing[key] != config[key] for key in ("name", "output", "legacy_experiment")):
            raise ValueError("Existing settings identify another campaign; use a new campaign name")
        if (Path(config["output"]) / "campaign.json").exists():
            from experiments.campaign import frozen
            try:
                frozen(existing)
            except (ValueError, FileNotFoundError) as error:
                raise RuntimeError("This campaign was already frozen with an older package. Its results are preserved. "
                                   "Choose a new CAMPAIGN_NAME for the updated code.") from error
        else:
            # No experiment identity exists yet: preserve user choices, refreshing
            # only the transient paths for this exact uploaded bundle.
            existing.update(dataset=config["dataset"], bench=config["bench"])
            write_json(path, existing)
    else:
        write_json(path, config)
    print(f"Ready: {path}. Setup did not launch training. First run plan, then prepare.")
    return python, path


def run(python, campaign, command="plan", run_name=None, *extra):
    from training.runtime import stream_command
    arguments = [str(python), "-u", "-m", "experiments.run", command, "--campaign", str(campaign)]
    if run_name:
        arguments += ["--run", run_name]
    arguments += list(extra)
    log = Path(campaign).parent / "notebook-logs" / f"{command}-{__import__('time').time_ns()}.log"
    stream_command(arguments, log, env={"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}, cwd=ROOT)


def setup_harness(campaign):
    # Called from the actual Colab notebook's Python (3.12+), not the isolated
    # training Python 3.11. u2604.py needs os.unshare and checks it is on Colab.
    from experiments.campaign import frozen, load, stage
    from experiments.harness import ready, setup as install
    config = load(campaign)
    frozen(config)
    if ready(config):
        print("Pinned headless-agent environment is already available")
        return
    with stage(config, "headless harness setup", 0.75):
        install(config)
