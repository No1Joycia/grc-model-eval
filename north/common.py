"""Small dependency-free provenance helpers shared by the launcher and workers."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def seal(value):
    return dict(value, identity=identity(value))


def verified(path):
    value = read(path)
    if value.get("identity") != identity({k: v for k, v in value.items() if k != "identity"}):
        raise ValueError(f"Record identity changed: {path}")
    return value


def files(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): sha(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def check_files(directory, mapping):
    directory = Path(directory).resolve()
    for name, digest in mapping.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or sha(path) != digest:
            raise ValueError(f"File changed or unsafe path: {name}")


def config():
    return read(ROOT / "north/config.json")


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]
