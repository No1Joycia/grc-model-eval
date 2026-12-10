"""Package current workspace code and the private v3 release for Colab upload."""
import argparse
from pathlib import Path
import zipfile

from training.common import ROOT, sha256


def package(bench, release, output):
    bench, release, output = Path(bench), Path(release), Path(output)
    if output.exists():
        raise FileExistsError(output)
    files = {}
    suffixes = {".py", ".json", ".jinja", ".sh", ".txt", ".md"}
    for folder in ("training", "data", "serve", "convert", "trial_eval"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix in suffixes and not {".venv", "vendor", "__pycache__"} & set(path.parts):
                files["code/" + path.relative_to(ROOT).as_posix()] = path
    # Only development fixtures and training-team exclusion IDs enter this package.
    for folder in ("items/tier_k/dev", "items/tier_f/dev", "items/tier_a/dev"):
        for path in sorted((bench / folder).rglob("*")):
            if path.is_file():
                files["grc-bench/" + path.relative_to(bench).as_posix()] = path
    for name in ("src/grcbench/__init__.py", "src/grcbench/common/__init__.py", "src/grcbench/common/tokens.py",
                 "src/grcbench/common/canary.py", "handoff/training_team/test_twins.tsv",
                 "handoff/training_team/exclude_question_ids.txt"):
        files["grc-bench/" + name] = bench / name
    files["qoherent_v3.zip"] = release
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
    temporary.replace(output)
    print(f"Private Colab package: {output}")
    print(f"SHA-256: {sha256(output)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    package(args.bench, args.release, args.output)
