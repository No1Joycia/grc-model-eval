"""Merge, convert and verify experiment artifacts without changing old runs."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from training.common import ROOT, identity, read_json, sha256, write_json


def label_for(name, checkpoint=None):
    if checkpoint is not None and checkpoint <= 0:
        raise ValueError("checkpoint must be a positive optimizer step")
    return name if checkpoint is None else f"{name}__step{checkpoint}"


def model_record(config, label):
    directory = Path(config["output"]) / "models" / label
    record = read_json(directory / "artifact.json")
    if identity({k: v for k, v in record.items() if k != "identity"}) != record["identity"]:
        raise ValueError("Export manifest identity changed")
    for name, digest in record["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Exported artifact changed: {directory / name}")
    return record


def export(config, name, checkpoint=None, final=False):
    from training.export import export as merge
    label = label_for(name, checkpoint)
    root = Path(config["output"])
    destination = root / "models" / label
    if (destination / "artifact.json").exists():
        record = model_record(config, label)
        if record.get("checkpoint") != checkpoint:
            raise ValueError("Export checkpoint changed")
        print(f"Verified existing artifact: {label}")
        if final:
            write_handoff(config, record)
        return
    if shutil.disk_usage(root).free < (20 if final else 7) * 2**30:
        raise RuntimeError("Need 20 GiB destination space for final exports or 7 GiB for a pilot export")
    work = Path(os.environ.get("EXPERIMENT_WORK", "/content/nanbeige-campaign-work")) / label
    work.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(work).free < 25 * 2**30:
        raise RuntimeError("Need at least 25 GiB free runtime disk for merging and conversion")
    prepared = root / ("final/prepared" if name == "final" else f"runs/{name}/prepared")
    run = root / ("final/train" if name == "final" else f"runs/{name}/train")
    merged = work / "merged"
    expected = dict(prepared=read_json(prepared / "manifest.json")["identity"],
                    run=read_json(run / "run.json")["identity"], checkpoint=checkpoint,
                    result_sha256=sha256(run / "result.json"))
    marker = work / "merge-source.json"
    if merged.exists():
        if not marker.exists() or read_json(marker) != expected:
            raise ValueError("Scratch merge provenance differs; use a fresh runtime scratch directory")
    else:
        merge(prepared, run, merged, checkpoint)
        write_json(marker, expected)
    llama = work.parent / "llama"
    env = dict(os.environ, VARIANT="cuda", LLAMA_CPP_DIR=str(llama),
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
               LD_LIBRARY_PATH=str(llama) + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
               QUANTS="Q8_0 Q5_K_M Q4_K_M" if final else "Q8_0")
    subprocess.run(["bash", str(ROOT / "serve/install_llamacpp.sh")], env=env, check=True)
    subprocess.run(["bash", str(ROOT / "convert/setup.sh")], env=env, check=True)
    converted = work / "converted"
    if converted.exists() and not (converted / "verified.json").exists():
        if converted.resolve().parent != work.resolve():
            raise ValueError("Unexpected conversion scratch path")
        shutil.rmtree(converted)
    if (converted / "verified.json").exists():
        for filename, digest in read_json(converted / "verified.json").items():
            if sha256(converted / filename) != digest:
                raise ValueError("Scratch conversion checksum changed")
    subprocess.run(["bash", str(ROOT / "convert/to_gguf.sh"), str(merged), str(converted), "Nanbeige"],
                   env=env, check=True)
    checksums = {p.name: sha256(p) for p in converted.glob("*.gguf")}
    write_json(converted / "verified.json", checksums)
    wanted = ("BF16", "Q8_0", "Q5_K_M", "Q4_K_M") if final else ("Q8_0",)
    destination.mkdir(parents=True, exist_ok=True)
    for precision in wanted:
        filename = f"Nanbeige-{precision}.gguf"
        partial = destination / (filename + ".partial")
        shutil.copy2(converted / filename, partial)
        if sha256(partial) != checksums[filename]:
            raise ValueError("Export copy failed checksum verification")
        partial.replace(destination / filename)
    record = dict(label=label, checkpoint=checkpoint, source=expected,
                  files={f"Nanbeige-{precision}.gguf": checksums[f"Nanbeige-{precision}.gguf"] for precision in wanted})
    record["identity"] = identity(record)
    write_json(destination / "artifact.json", record)
    if final:
        write_handoff(config, record)


def write_handoff(config, record):
    import yaml
    root = Path(config["output"])
    final_recipe = read_json(root / "final/recipe.json")
    mapping = {"nb-bf16-s1": "Nanbeige-BF16.gguf", "nb-q8-final": "Nanbeige-Q8_0.gguf",
               "nb-q5km-final": "Nanbeige-Q5_K_M.gguf", "nb-q4-final": "Nanbeige-Q4_K_M.gguf"}
    if not set(mapping.values()) <= record["files"].keys():
        raise ValueError("Final benchmark handoff requires all four precision artifacts")
    declaration = yaml.safe_load((Path(config["bench"]) / "docs/preregistration/run_list.yaml").read_text())
    declared = {row["id"]: row for row in declaration["configurations"]}
    if declaration["status"] != "declared" or not set(mapping) <= declared.keys():
        raise ValueError("Final artifact IDs do not match the existing declared benchmark")
    commands = {}
    for config_id in mapping:
        tiers = declared[config_id]["tiers"]
        commands[config_id] = dict(
            K=f'./gb tier-k run --split test --allow-test --config-id {config_id} --n {tiers["K"]["n"]} '
              '--base-url <SERVER_URL> --model nanbeige42 --reason "frozen final Nanbeige model" --out <NEW_K_OUTPUT>',
            F=f'./gb tier-a tier-f <APPROVED_TIER_F_TEST_DIRECTORIES> --config-id {config_id} --samples {tiers["F"]["n"]} '
              '--base-url <SERVER_URL> --model nanbeige42 --reason "frozen final Nanbeige model"')
        if "A" in tiers:
            commands[config_id]["A"] = (f'./gb tier-a run <APPROVED_TIER_A_TEST_DIRECTORIES> --config-id {config_id} '
                f'--samples {tiers["A"]["k"]} --base-url <SERVER_URL> --model nanbeige42 '
                '--reason "frozen final Nanbeige model"')
    write_json(root / "final/benchmark-handoff.json", dict(
        artifact=record, recipe_sha256=sha256(root / "final/recipe.json"), configuration_files=mapping,
        declarations={key: declared[key] for key in mapping}, command_templates=commands,
        benchmark_commit=final_recipe["benchmark_commit"],
        instructions="Use the existing declared GRC-Bench configurations, sample counts, grading and run log. "
                     "BFCL and efficiency measurements follow the existing benchmark workflow. "
                     "No test-split runs were launched by the experiment runner."))
