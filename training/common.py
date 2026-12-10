"""Experiment records, checksums, and atomic local writes."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def configuration(profile=None):
    config = read_json(ROOT / "training/config.json")
    if profile is not None:
        if profile not in ("a100",):
            raise ValueError(f"Unknown training profile: {profile}")
        config.update(read_json(ROOT / "training/profiles" / f"{profile}.json"))
        config["profile"] = profile
    config["model"] = read_json(ROOT / "serve/models.json")["models"]["nanbeige42"]["source"]
    return config


def code_hashes():
    paths = sorted((ROOT / "training").glob("*.py"))
    paths += sorted((ROOT / "training/profiles").glob("*.json"))
    paths += [ROOT / "training/config.json", ROOT / "training/requirements.txt",
              ROOT / "training/evaluation-requirements.txt",
              ROOT / "serve/templates/nanbeige42.jinja", ROOT / "data/loader.py"]
    paths += sorted((ROOT / "experiments").glob("*.py"))
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths}
