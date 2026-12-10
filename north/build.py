"""Build a credential-free upload bundle from frozen inputs and this new runner."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

from north.common import ROOT, check_files, config, identity, read, sha, verified, write


def build(workspace, destination, prepared=None):
    workspace, destination = Path(workspace), Path(destination)
    source = workspace / "deliverables/experiments/nanbeige-recipe-experiments-v1.zip"
    if sha(source) != "3985d09b70cf5639d2b4b17aa765c04b11ede8258c180e1d4a298b0d07cc5101":
        raise ValueError("Original frozen dataset bundle changed")
    repair = workspace / "deliverables/hyperstack/nanbeige-evaluation-repair-v1.1.zip"
    if sha(repair) != "b22e3e27108b17bf60916058d975ddf6c121b7e7aa5ea6fd02cf7dac64e569fe":
        raise ValueError("Repaired benchmark bundle changed")
    entries = {}
    with zipfile.ZipFile(source) as archive:
        record = json.loads(archive.read("BUNDLE.json"))
        for name, digest in record["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Original bundle file changed: " + name)
        with zipfile.ZipFile(io.BytesIO(archive.read("qoherent_v3.zip"))) as dataset:
            for name in dataset.namelist():
                if not name.endswith("/"):
                    entries["dataset/" + name] = dataset.read(name)
        for name in archive.namelist():
            if name.startswith(("data/", "training/", "experiments/", "serve/", "convert/", "trial_eval/")) and not name.endswith("/"):
                entries[name] = archive.read(name)
    with zipfile.ZipFile(repair) as archive:
        with zipfile.ZipFile(io.BytesIO(archive.read("grc-bench-eval-repair-v1.zip"))) as bench:
            for name in bench.namelist():
                if not name.endswith("/"):
                    entries["benchmark/" + name] = bench.read(name)
        entries["support/grcbench_colab_steps.py"] = archive.read("grcbench_colab_steps.py") if "grcbench_colab_steps.py" in archive.namelist() else entries.get("support/grcbench_colab_steps.py", b"")
    if not entries["support/grcbench_colab_steps.py"]:
        # Use the original helper, not the mutable working-tree copy.
        with zipfile.ZipFile(source) as archive:
            entries["support/grcbench_colab_steps.py"] = archive.read("support/grcbench_colab_steps.py")
    for path in sorted((ROOT / "north").glob("*")):
        if path.is_file() and path.suffix in {".py", ".json", ".jinja", ".txt", ".sh", ".md", ".lock"}:
            data = path.read_bytes()
            if path.suffix in {".py", ".sh", ".md", ".txt"}:
                data = data.replace(b"\r\n", b"\n")
            entries[path.relative_to(ROOT).as_posix()] = data
    if prepared:
        prepared = Path(prepared)
        record = verified(prepared / "manifest.json")
        check_files(prepared, record["files"])
        if record["config"] != config() or record["cohort_sha256"] != sha(ROOT / "north/cohort.json"):
            raise ValueError("CPU-prepared data belongs to a different campaign")
        for path in sorted(prepared.rglob("*")):
            if path.is_file():
                entries["frozen-prepared/" + path.relative_to(prepared).as_posix()] = path.read_bytes()
    for name in entries:
        if name.startswith("/") or ".." in Path(name).parts or "__pycache__" in name:
            raise ValueError("Unsafe bundle member")
    manifest = dict(files={n: hashlib.sha256(v).hexdigest() for n, v in sorted(entries.items())},
        model=config(), source_bundle_sha256=sha(source), repair_bundle_sha256=sha(repair),
        status="Prepared and CPU-tested. A100 NF4 training/export/inference checks remain mandatory.")
    entries["PACKAGE.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 8, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100755 if name.endswith(".sh") or name.endswith("/gb") else 0o100644) << 16
            archive.writestr(info, data)
    record = dict(path=str(destination), sha256=sha(destination), bytes=destination.stat().st_size,
                  package_identity=identity(manifest), files=len(manifest["files"]))
    write(destination.with_suffix(".json"), record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    build(args.workspace, args.output, args.prepared)
