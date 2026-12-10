"""Build the private campaign upload bundle and a staged Colab notebook."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

from training.common import ROOT, sha256


def build(bench, release, output):
    bench, release, output = map(Path, (bench, release, output))
    if output.exists():
        raise FileExistsError(output)
    if subprocess.check_output(["git", "-C", str(bench), "status", "--porcelain"], text=True).strip():
        raise ValueError("Benchmark checkout must be clean")
    commit = subprocess.check_output(["git", "-C", str(bench), "rev-parse", "HEAD"], text=True).strip()
    snapshot = subprocess.check_output(["git", "-C", str(bench), "archive", "--format=tar", commit])
    prefixes = ("src/grcbench/", "items/tier_k/dev/", "items/tier_f/dev/", "items/tier_a/dev/", "tests/fixtures/")
    names = {"gb", "pyproject.toml", "reports/block_catalog.json", "docs/preregistration/run_list.yaml",
             "docs/preregistration/preregistration.md", "tests/test_sandbox_masks.py", "tests/test_common.py",
             "tests/test_tier_a_runner.py", "handoff/training_team/test_twins.tsv",
             "handoff/training_team/exclude_question_ids.txt"}
    exclude = {"src/grcbench/tier_a/first_set.py", "src/grcbench/tier_a/second_set.py", "src/grcbench/tier_a/spec_drafts.py"}
    files = {}
    with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
        for item in archive:
            if item.isfile() and (item.name in names or item.name.startswith(prefixes)) and item.name not in exclude:
                files[item.name] = archive.extractfile(item).read()
    sys.path.insert(0, str(bench / "src"))
    from grcbench.common.colab_package import check_content, test_texts, dev_review_records
    files.update(dev_review_records(bench))
    check_content(files, test_texts())
    files["colab/u2604.py"] = (bench / "handoff/colab/u2604.py").read_bytes()
    provenance = dict(commit=commit, files={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    files["SNAPSHOT.json"] = json.dumps(provenance, indent=2).encode()
    files["VERSION.txt"] = f"GRC-Bench commit {commit} (verified offline snapshot)\nDevelopment tasks only\n".encode()
    harness = io.BytesIO()
    with zipfile.ZipFile(harness, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr("grc-bench-colab/" + name, data)
    bundle = {"grc-bench/" + name: data for name, data in files.items()}
    bundle.update({"support/grc-bench-colab.zip": harness.getvalue(),
                   "support/grcbench_colab_steps.py": (bench / "handoff/colab/grcbench_colab_steps.py").read_bytes(),
                   "qoherent_v3.zip": release.read_bytes()})
    for directory in ("experiments", "training", "data", "serve", "convert", "trial_eval"):
        for path in sorted((ROOT / directory).rglob("*")):
            if (path.is_file() and path.suffix in {".py", ".json", ".jinja", ".sh", ".txt", ".md"}
                    and not {"__pycache__", ".venv", "vendor"} & set(path.parts)):
                data = path.read_bytes()
                bundle[path.relative_to(ROOT).as_posix()] = data.replace(b"\r\n", b"\n") if path.suffix == ".sh" else data
    bundle["BUNDLE.json"] = json.dumps(dict(benchmark_commit=commit,
        files={name: hashlib.sha256(data).hexdigest() for name, data in bundle.items()}), indent=2).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(bundle.items()):
            archive.writestr(name, data)
    digest = sha256(output)
    def cell(kind, source):
        value = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            value.update(execution_count=None, outputs=[])
        return value
    cells = [
        cell("markdown", "# Nanbeige recipe experiments — staged Colab Pro workflow\n\n"
             "Select **A100**. Upload the accompanying ZIP to **My Drive/grc-finetune/**. "
             "You also need the completed `nanbeige-sft-a100-v3` experiment in that Drive folder "
             "and access to Qoherent's GRC-Agent repository. Setup does not train. "
             "Use one named command at a time; do not use Run all to launch a campaign. "
             "After a package update, reopen this notebook from Drive and restart the Python session.\n"),
        cell("code", f'BUNDLE_NAME = "{output.name}"\nBUNDLE_SHA256 = "{digest}"\n'
             'CAMPAIGN_NAME = "nanbeige-recipes-v1"\nDRIVE_ROOT = "/content/drive/MyDrive/grc-finetune"\n'),
        cell("code", 'from google.colab import drive\nfrom pathlib import Path\nimport hashlib, sys, zipfile\n'
             'drive.mount("/content/drive")\narchive = Path(DRIVE_ROOT) / BUNDLE_NAME\n'
             'with archive.open("rb") as handle:\n    assert hashlib.file_digest(handle, "sha256").hexdigest() == BUNDLE_SHA256\n'
             'bundle = Path("/content/nanbeige-campaign") / BUNDLE_SHA256[:12]\n'
             'loaded = sys.modules.get("experiments")\n'
             'if loaded is not None and Path(loaded.__file__).resolve().parent.parent != bundle.resolve():\n'
             '    raise RuntimeError("Updated campaign package: restart the Python session, then rerun setup.")\n'
             'with zipfile.ZipFile(archive) as z:\n'
             '    for item in z.infolist():\n'
             '        assert (bundle / item.filename).resolve().is_relative_to(bundle.resolve())\n'
             '        assert item.external_attr >> 16 & 0o170000 != 0o120000\n'
             '    z.extractall(bundle)\n'
             'sys.path.insert(0, str(bundle))\nfrom experiments import colab as campaign\n'
             'python, settings = campaign.setup(bundle, CAMPAIGN_NAME, DRIVE_ROOT)\n'
             'campaign.run(python, settings, "plan")\n'),
        cell("markdown", "## Run one stage\n"
             "Edit COMMAND, RUN and EXTRA below, then run the next cell. "
             "Start with `prepare`. For each initial recipe: `preflight`, `train` with `--smoke`, "
             "`train` without it, then `export`. Initial recipes: mixed_control, mixed_gentle, qna_only, traces_only. "
             "These are separate runs from the original base. Commands print estimates and check the 25-hour active-stage budget.\n"),
        cell("code", 'COMMAND = "plan"  # prepare / preflight / train / export / evaluate / report / finalize\n'
             'RUN = None  # mixed_control / mixed_gentle / qna_only / traces_only / base / current / final\n'
             'EXTRA = []  # training smoke: ["--smoke"]; evaluation smoke: ["--mode", "smoke"]\n'
             'campaign.run(python, settings, COMMAND, RUN, *EXTRA)\n'),
        cell("markdown", "## Headless harness setup\n"
             "After prepare, set SETUP_HARNESS=True and run this cell from the notebook's Python. "
             "It installs the existing pinned GNU Radio/headless-agent environment and checks its sandbox. "
             "Do this once per runtime before evaluate; private repository access may need authentication.\n"),
        cell("code", 'SETUP_HARNESS = False\nif SETUP_HARNESS:\n    campaign.setup_harness(settings)\n'),
        cell("markdown", "## Evaluate and choose a recipe\n"
             "Use the stage cell with evaluate and RUN=base, current, or an exported recipe. "
             "Start with EXTRA=[\"--mode\",\"smoke\"], then screen or pilot. "
             "Screen completes 2 F, 2 A and 20 independent K questions; pilot expands to 10 F and 6 A. "
             "Use pilot for mixed contenders and screen for the diagnostic qna_only/traces_only arms. Saved tasks resume. "
             "A different checkpoint uses --checkpoint STEP after exporting it. Run report, fill blank correctness "
             "cells in review/blinded.csv (0 or 1), then rerun report. Single-category arms cannot win.\n\n"
             "After a complete recommendation, finalize freezes the final recipe only. It allocates a separate "
             "6-hour final-stage budget by default. Then use RUN=final for preflight, smoke, train and export. "
             "Final exports include BF16, Q8_0, Q5_K_M and Q4_K_M plus a benchmark handoff. "
             "No final benchmark/test-split evaluation starts here.\n\n"
             "After a dead runtime leaves a lock, reconnect and use COMMAND=recover. Never recover while a stage is running.\n")]
    for index, value in enumerate(cells):
        value["id"] = f"recipe-{index:02}"
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU",
        kernelspec=dict(display_name="Python 3", name="python3"), language_info=dict(name="python")), cells=cells)
    notebook_path = output.parent / "nanbeige_recipe_experiments.ipynb"
    notebook_path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(dict(bundle=str(output), sha256=digest, notebook=str(notebook_path), benchmark_commit=commit), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.bench, args.release, args.output)
