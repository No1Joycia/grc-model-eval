"""Versioned, verified rclone snapshots. Completion marker is always copied last."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

from .common import PACKAGE, checked, files, read, seal, verified, write
from .config import load


def rclone(*args):
    binary = shutil.which('rclone')
    if not binary:
        raise RuntimeError('Install/configure rclone; credentials stay outside this project')
    subprocess.run([binary, *map(str, args)], check=True)


def backup(root):
    root = Path(root)
    config = load(root)
    remote = config['storage']['remote']
    if not remote:
        raise ValueError('Set storage.remote to a dedicated rclone remote:path')
    # Called under project lock, synchronously after checkpoint commits. No model
    # downloads, credentials, caches or export staging are included.
    with tempfile.TemporaryDirectory(prefix='qoherent-backup-', dir=root) as temp:
        staging = Path(temp)
        for name in ('config.yaml', 'accepted.json', 'prepared', 'execution.json', 'run.json', 'check.json', 'checkpoints', 'result.json', 'metrics.jsonl', 'attempts.jsonl', 'status.json'):
            source = root / name
            if source.is_dir():
                shutil.copytree(source, staging / name)
            elif source.is_file():
                shutil.copy2(source, staging / name)
        checkpoints = staging / 'checkpoints'
        if checkpoints.exists():
            for p in checkpoints.iterdir():
                if p.name.endswith('.partial') or not (p / 'complete.json').exists():
                    shutil.rmtree(p)
        for name in ('export-hf', 'export-q8_0', 'export-q4_k_m'):
            export = root / name
            if export.exists():
                marker = verified(export / 'checksums.json')
                checked(export, marker['files'])
                shutil.copytree(export, staging / name)
        shutil.copytree(PACKAGE, staging / 'pipeline-code/finetune',
                        ignore=shutil.ignore_patterns('__pycache__', 'tests', '*.pyc'))
        # Wheels do not place pyproject.toml next to site-packages. Ship a copy
        # inside the package so installed CLI backups are self-contained too.
        shutil.copy2(PACKAGE / 'assets/project.toml', staging / 'pipeline-code/pyproject.toml')
        snapshot = seal(dict(created=time.time(), files=files(staging)))
        destination = remote.rstrip('/') + '/snapshots/' + str(int(time.time())) + '-' + uuid.uuid4().hex[:8]
        rclone('copy', staging, destination)
        # Download-based check validates bytes even when providers lack compatible hashes.
        rclone('check', staging, destination, '--download', '--one-way')
        write(staging / 'backup-complete.json', snapshot)
        rclone('copyto', staging / 'backup-complete.json', destination + '/backup-complete.json')
        write(root / 'last-backup.json', dict(remote=destination, identity=snapshot['identity'], epoch=time.time()))
        return dict(remote=destination, identity=snapshot['identity'])


def restore(remote, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Restore requires a new directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='restore-', suffix='.partial', dir=destination.parent))
    try:
        rclone('copy', remote, staging)
        marker = verified(staging / 'backup-complete.json')
        checked(staging, marker['files'])
        # Reuse verified prepared data without needing original paths on this host.
        load(staging)
        write(staging / 'restored.json', dict(epoch=time.time(), snapshot=marker['identity']))
        staging.rename(destination)
        return dict(restored=str(destination), files=len(marker['files']), next='Install pipeline-code with pip; setup GPU runtime; check; train --resume')
    finally:
        if staging.exists():
            shutil.rmtree(staging)
