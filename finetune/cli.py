"""The notebook and shell share this small, CUDA-free command surface."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from .common import project_lock, read, write
from .config import initialize, load
from .profiles import PROFILES, profile


def parser():
    cli = argparse.ArgumentParser(prog='qoherent-ft', description='Q&A + trace QLoRA pipeline (experimental CPU-tested preview)')
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('models', help='List pinned profiles and qualification state')
    commands.add_parser('doctor', help='Inspect host tools; does not allocate GPUs')
    verify = commands.add_parser('verify-export', help='Reload a standalone HF export and verify a synthetic native tool call')
    verify.add_argument('directory', type=Path)
    setup = commands.add_parser('setup', help='Install isolated pinned runtime using uv')
    setup.add_argument('--model', choices=PROFILES, required=True)
    setup_modes = setup.add_mutually_exclusive_group()
    setup_modes.add_argument('--gpu', action='store_true')
    setup_modes.add_argument('--converter', action='store_true', help='Isolated CPU llama.cpp converter runtime')
    init = commands.add_parser('init', help='Create a new reviewable configuration')
    init.add_argument('--model', choices=PROFILES, required=True)
    for name in ('qna', 'traces', 'dataset', 'remote'):
        init.add_argument('--' + name)
    init.add_argument('--preset', choices=('generic', 'qoherent'), default='generic')
    init.add_argument('--interruptible', action='store_true')
    init.add_argument('--out', required=True)
    for name in ('prepare', 'accept', 'plan', 'check', 'train', 'status', 'backup', 'export', 'probe'):
        command = commands.add_parser(name)
        command.add_argument('project', type=Path)
        if name == 'accept':
            command.add_argument('--reviewed', action='store_true', required=True, help='I reviewed every exclusion/capping report')
        if name == 'train':
            command.add_argument('--resume', action='store_true')
        if name == 'export':
            command.add_argument('--format', choices=('hf', 'gguf'), default='hf')
            command.add_argument('--quant', choices=('Q8_0', 'Q4_K_M'), default='Q8_0')
            command.add_argument('--llama-source', type=Path)
            command.add_argument('--quantizer', type=Path)
    restore = commands.add_parser('restore')
    restore.add_argument('--remote', required=True, help='Exact snapshot path printed by backup')
    restore.add_argument('--out', required=True)
    return cli


def run(args):
    if args.command == 'verify-export':
        from .runtime import verify_export
        return verify_export(args.directory)
    if args.command == 'models':
        return [profile(name) for name in PROFILES]
    if args.command == 'doctor':
        return dict(platform=platform.platform(), python=sys.version.split()[0],
                    tools={n: shutil.which(n) is not None for n in ('uv', 'rclone', 'nvidia-smi', 'git')},
                    qualification='All five profiles experimental; real GPU qualification separately required')
    if args.command == 'setup':
        from .runtime import setup
        return setup(args.model, args.gpu, args.converter)
    if args.command == 'init':
        return initialize(args.out, args.model, args.qna, args.traces, args.dataset, args.preset, args.remote, args.interruptible)
    if args.command == 'restore':
        from .storage import restore
        return restore(args.remote, args.out)
    root = args.project.resolve()
    if args.command == 'status':
        if not (root / 'status.json').exists():
            return dict(phase='not_started')
        result = read(root / 'status.json')
        result['heartbeat_age_seconds'] = time.time() - result['updated_epoch']
        if (root / 'heartbeat.json').exists():
            result['heartbeat'] = read(root / 'heartbeat.json')
            result['heartbeat_age_seconds'] = time.time() - result['heartbeat']['epoch']
            if not result['heartbeat']['active']:
                result['liveness'] = 'worker stopped'
        if result['phase'] not in ('completed', 'failed', 'preflight_passed') and result['heartbeat_age_seconds'] > 300:
            result['liveness'] = 'stale; inspect process; this file does not prove training is running'
        return result
    with project_lock(root):
        config = load(root)
        if args.command == 'plan':
            return dict(config=config, profile=profile(config['model']), next='prepare -> review -> accept if needed -> check -> train -> export',
                        runtime_cap_hours=config['execution']['max_hours'], estimated_max_usd=(config['execution']['hourly_usd'] * config['execution']['max_hours'] if config['execution']['hourly_usd'] else None),
                        billing='VM charges continue after the process stops. Manage VM manually; no hibernation API calls.')
        if args.command == 'accept':
            from .prepare import inspect
            _, manifest = inspect(root, require_accept=False)
            write(root / 'accepted.json', dict(prepared=manifest['identity'], reviewed_epoch=time.time()))
            return dict(accepted=manifest['identity'])
        if args.command == 'backup':
            from .storage import backup
            return backup(root)
        from .runtime import launch
        options = {}
        if args.command == 'train':
            options['resume'] = args.resume
        if args.command == 'export':
            options = dict(format=args.format, quant=args.quant,
                           llama_source=str(args.llama_source.resolve()) if args.llama_source else None,
                           quantizer=str(args.quantizer.resolve()) if args.quantizer else None)
        launch(args.command, root, config['model'], **options)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        if result is not None:
            print(json.dumps(result, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, subprocess.SubprocessError) as error:
        print(f'qoherent-ft: {error}', file=sys.stderr)
        return 2
