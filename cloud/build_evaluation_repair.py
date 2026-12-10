"""Build a separately versioned evaluation repair; never rewrite the training ZIP."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from runner import SOURCE_SHA


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(source, bench, output, selection):
    source, bench, output = map(Path, (source, bench, output))
    original = source.read_bytes()
    if digest(original) != SOURCE_SHA:
        raise ValueError("Expected the unchanged frozen training bundle")
    with zipfile.ZipFile(io.BytesIO(original)) as z:
        old_zip = z.read("support/grc-bench-colab.zip")
    with zipfile.ZipFile(io.BytesIO(old_zip)) as z:
        prefix = "grc-bench-colab/"
        files = {n[len(prefix):]: z.read(n) for n in z.namelist() if n.startswith(prefix) and not n.endswith("/")}
    parent_snapshot = files["SNAPSHOT.json"]
    snapshot = json.loads(parent_snapshot)
    commit = subprocess.check_output(["git", "-C", str(bench), "rev-parse", "HEAD"], text=True).strip()
    if commit != snapshot["commit"]:
        raise ValueError("Review decisions must come from the frozen benchmark commit")
    subprocess.run(["git", "-C", str(bench), "diff", "--exit-code", "HEAD", "--", "reviews", "items"], check=True)
    sys.path.insert(0, str(bench / "src"))
    from grcbench.common.colab_package import dev_review_records, check_content, test_texts
    additions = dev_review_records(bench)
    additions["src/grcbench/common/dev_preflight.py"] = (bench / "src/grcbench/common/dev_preflight.py").read_bytes()
    check_content(additions, test_texts())
    if set(additions) & files.keys():
        raise ValueError("Repair must not replace existing benchmark runtime files")
    files.update(additions)
    provenance = dict(commit=commit, parent_snapshot_sha256=digest(parent_snapshot),
                      parent_package_sha256=digest(old_zip),
                      repair="development review eligibility records and CPU preflight",
                      additions={n: digest(b) for n, b in additions.items()},
                      files={n: digest(b) for n, b in files.items() if n not in {"SNAPSHOT.json", "VERSION.txt"}})
    files["SNAPSHOT.json"] = json.dumps(provenance, indent=2).encode()
    files["VERSION.txt"] = (f"GRC-Bench commit {commit} (derived evaluation package)\n"
                            f"Parent snapshot {digest(parent_snapshot)}\nDevelopment tasks only\n").encode()
    harness = io.BytesIO()
    with zipfile.ZipFile(harness, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            z.writestr(prefix + name, data)
    package = {"grc-bench-eval-repair-v1.zip": harness.getvalue()}
    package["frozen-selection.json"] = Path(selection).read_bytes()
    here = Path(__file__).parent
    for name in ("runner.py", "evaluation_repair.py"):
        package[name] = (here / name).read_bytes().replace(b"\r\n", b"\n")
    package["README.md"] = ("# Evaluation repair v1\n" + (here / "README.md").read_text(
        encoding="utf-8").split("## Evaluation repair v1 (December 7)", 1)[1]).encode()
    manifest = dict(source_bundle_sha256=SOURCE_SHA, parent_benchmark_snapshot_sha256=digest(parent_snapshot),
                    benchmark_snapshot_sha256=digest(files["SNAPSHOT.json"]), benchmark_commit=commit,
                    files={n: digest(b) for n, b in package.items()})
    package["REPAIR.json"] = json.dumps(manifest, indent=2).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(package.items()):
            z.writestr(name, data)
    print(json.dumps(dict(path=str(output), sha256=digest(output.read_bytes()), **manifest), indent=2))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    a = p.parse_args()
    build(a.source, a.bench, a.output, a.selection)
