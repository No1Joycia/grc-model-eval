"""Portable, atomic records and immutable experiment fingerprints."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

PACKAGE = Path(__file__).resolve().parent


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def seal(value):
    return dict(value, identity=identity(value))


def verified(path):
    value = read(path)
    if value.get("identity") != identity({k: v for k, v in value.items() if k != "identity"}):
        raise ValueError(f"Manifest identity mismatch: {path}")
    return value


def files(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts
            and not p.name.endswith(".partial")}


def checked(root, mapping):
    root = Path(root).resolve()
    for name, digest in mapping.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing, changed or unsafe artifact: {name}")


def code_identity():
    paths = [p for p in PACKAGE.rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and "tests" not in p.parts and p.suffix in {".py", ".json", ".jinja", ".txt", ".lock", ".toml"}]
    return identity({p.relative_to(PACKAGE).as_posix(): sha(p) for p in sorted(paths)})


def json_lines(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                yield number, json.loads(line)


@contextmanager
def project_lock(root):
    """Kernel locks release after crashes; the file itself is not a running flag."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another command owns this project; inspect status before retrying") from error
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def status(root, phase, **values):
    write(Path(root) / "status.json", dict(phase=phase, updated_epoch=time.time(), **values))
