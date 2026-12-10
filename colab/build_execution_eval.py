"""Build a private, offline-source Colab bundle for the completed SFT run."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

FROZEN_SHA256 = "c3975b4ba5d89fc3dea978db4840767fb2a949f3b126ab806471d6c433aa2ce5"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(bench, frozen, output):
    bench, frozen, output = map(Path, (bench, frozen, output))
    if output.exists():
        raise FileExistsError(output)
    frozen_bytes = frozen.read_bytes()
    if digest(frozen_bytes) != FROZEN_SHA256:
        raise ValueError("Use the original nanbeige-finetune-colab-a100-v3.zip")
    with zipfile.ZipFile(io.BytesIO(frozen_bytes)) as archive:
        commit = json.loads(archive.read("code/training/config.json"))["benchmark_commit"]
    snapshot_bytes = subprocess.check_output(["git", "-C", str(bench), "archive", "--format=tar", commit])
    files = {}
    trees = ("src/grcbench/", "items/tier_k/dev/", "items/tier_f/dev/", "items/tier_a/dev/", "tests/fixtures/")
    single = {"gb", "pyproject.toml", "reports/block_catalog.json", "docs/preregistration/run_list.yaml",
              "tests/test_sandbox_masks.py", "tests/test_common.py", "tests/test_tier_a_runner.py"}
    excluded = {"src/grcbench/tier_a/first_set.py", "src/grcbench/tier_a/second_set.py",
                "src/grcbench/tier_a/spec_drafts.py"}
    with tarfile.open(fileobj=io.BytesIO(snapshot_bytes)) as archive:
        for member in archive:
            name = member.name
            if member.isfile() and (name in single or name.startswith(trees)) and name not in excluded:
                files[name] = archive.extractfile(member).read()
    # Use the benchmark's own guard against accidentally packaging test content.
    sys.path.insert(0, str(bench / "src"))
    from grcbench.common.colab_package import check_content, test_texts
    check_content(files, test_texts())
    snapshot = dict(commit=commit, source="git archive of the experiment's pinned commit; development fixtures only",
                    files={name: digest(data) for name, data in sorted(files.items())})
    files["SNAPSHOT.json"] = json.dumps(snapshot, indent=2).encode()
    files["VERSION.txt"] = f"GRC-Bench commit {commit} (verified offline source snapshot)\ndev split only\n".encode()
    files["colab/u2604.py"] = (bench / "handoff/colab/u2604.py").read_bytes()
    bench_zip = io.BytesIO()
    with zipfile.ZipFile(bench_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr("grc-bench-colab/" + name, data)
    here = Path(__file__).resolve().parent
    bundle = {"grc-bench-colab.zip": bench_zip.getvalue(), "frozen-training.zip": frozen_bytes,
              "execution_eval.py": (here / "execution_eval.py").read_bytes(),
              "execution_colab.py": (here / "execution_colab.py").read_bytes(),
              "grcbench_colab_steps.py": (bench / "handoff/colab/grcbench_colab_steps.py").read_bytes()}
    for name in ("pinned.sh", "install_llamacpp.sh", "run_local.sh"):
        bundle["serving/" + name] = (here.parent / "serve" / name).read_bytes().replace(b"\r\n", b"\n")
    bundle["runtime_support.py"] = (here.parent / "serve/runtime.py").read_bytes()
    bundle["BUNDLE.json"] = json.dumps(dict(benchmark_commit=commit, frozen_training_sha256=FROZEN_SHA256,
                                            files={name: digest(data) for name, data in bundle.items()}), indent=2).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in bundle.items():
            archive.writestr(name, data)
    bundle_sha = digest(output.read_bytes())
    def cell(kind, text):
        value = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == "code":
            value.update(execution_count=None, outputs=[])
        return value
    cells = [
        cell("markdown", "# Nanbeige: base vs fine-tuned execution evaluation\n\n"
             "Select an **A100 GPU** in Colab Pro to retain the original 64K server context comfortably. "
             "This notebook evaluates the saved models; it does not train or export models.\n\n"
             "Upload `nanbeige-execution-eval-v1.zip` to **My Drive/grc-finetune/**. "
             "Run cells in order. Setup checks the pinned GNU Radio, GRC-Agent and sandbox. "
             "Smoke evaluates one development F task and one A task per model. The full cell continues "
             "to 10 F + 6 A tasks per model, retaining smoke attempts. Each task has one attempt. "
             "Results and episode artifacts persist in a separate Drive folder. "
             "After updating this notebook, restart the Python session and reopen it from Drive before running setup.\n"),
        cell("code", f'EXPERIMENT = "nanbeige-sft-a100-v3"\nOUTPUT_NAME = "execution-eval-v1"\n'
             f'BUNDLE_NAME = "{output.name}"\nBUNDLE_SHA256 = "{bundle_sha}"\n'),
        cell("code", 'from google.colab import drive\nfrom pathlib import Path\nimport hashlib, sys, zipfile\n'
             'drive.mount("/content/drive")\nroot = Path("/content/drive/MyDrive/grc-finetune")\n'
             'archive = root / BUNDLE_NAME\n'
             'with archive.open("rb") as handle:\n    actual = hashlib.file_digest(handle, "sha256").hexdigest()\n'
             'assert actual == BUNDLE_SHA256, "Bundle checksum mismatch"\n'
             'bundle = Path("/content/nanbeige-execution") / BUNDLE_SHA256[:12]\n'
             'loaded = sys.modules.get("execution_colab")\n'
             'if loaded is not None and Path(loaded.__file__).resolve().parent != bundle.resolve():\n'
             '    raise RuntimeError("Updated evaluation package: restart the Python session, then rerun setup.")\n'
             'with zipfile.ZipFile(archive) as z:\n'
             '    for info in z.infolist():\n'
             '        assert (bundle / info.filename).resolve().is_relative_to(bundle.resolve())\n'
             '    z.extractall(bundle)\n'
             'sys.path.insert(0, str(bundle))\nimport execution_colab as evaluation\n'
             'experiment = root / EXPERIMENT\noutput = experiment / OUTPUT_NAME\n'
             'state = evaluation.setup(bundle, experiment, output)\n'),
        cell("markdown", "## Smoke check\nA wrong model answer is a result. An infrastructure error stops the run; inspect the saved logs before continuing.\n"),
        cell("code", "evaluation.run(state, limit=1)\n"),
        cell("markdown", "## Complete the development pilot\nCompleted tasks are reused after interruption. Keep this output name and bundle unchanged to resume. "
             "For an independent repeat, use a new OUTPUT_NAME. This does not run the final test split or grade Q&A correctness.\n"),
        cell("code", "evaluation.run(state)\n"),
        cell("code", 'from IPython.display import Markdown, display\ndisplay(Markdown((output / "report.md").read_text()))\nprint("Results:", output)\n')]
    notebook = dict(nbformat=4, nbformat_minor=5, metadata={"accelerator": "GPU", "colab": {"name": "evaluate_finetuned.ipynb"},
                    "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, cells=cells)
    # Stable cell IDs make the notebook valid nbformat 4.5.
    for index, value in enumerate(cells):
        value["id"] = f"execution-{index:02}"
    notebook_path = output.parent / "evaluate_finetuned.ipynb"
    notebook_path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    (here / "evaluate_finetuned.ipynb").write_bytes(notebook_path.read_bytes())
    print(json.dumps(dict(bundle=str(output), sha256=bundle_sha, notebook=str(notebook_path), benchmark_commit=commit), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.bench, args.frozen, args.output)
