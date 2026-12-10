"""Package only launcher code and instructions; never credentials or weights."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def build(output):
    here = Path(__file__).resolve().parent
    files = {}
    for name in ("runner.py", "bootstrap.sh", "install_training.sh", "README.md", "test_runner.py"):
        files[name] = (here / name).read_bytes().replace(b"\r\n", b"\n")
    record = dict(files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                  source_bundle_sha256="3985d09b70cf5639d2b4b17aa765c04b11ede8258c180e1d4a298b0d07cc5101",
                  tested_scope="Local unit tests, shell syntax and frozen source checks; no live Hyperstack run")
    files["PACKAGE.json"] = (json.dumps(record, indent=2) + "\n").encode()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 6, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps(dict(package=str(output), sha256=digest, bytes=output.stat().st_size), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    build(parser.parse_args().output)
