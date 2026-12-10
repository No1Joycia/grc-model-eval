"""Separate lightweight control, tokenizer CPU, and pinned CUDA environments."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from .common import PACKAGE, identity, sha, status
from .profiles import profile

WORKER_BOOTSTRAP = '''import importlib.util, runpy, sys
from pathlib import Path
package = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location("finetune", package / "__init__.py", submodule_search_locations=[str(package)])
module = importlib.util.module_from_spec(spec)
sys.modules["finetune"] = module
spec.loader.exec_module(module)
runpy.run_module("finetune.worker", run_name="__main__")
'''


def environment(model, gpu=False, converter=False):
    p = profile(model)
    family = 'converter' if converter else p['runtime']
    lock = PACKAGE / 'requirements' / (family + ('-gpu.lock' if gpu else '-cpu.lock'))
    cache = Path(os.environ.get('QOHERENT_FT_CACHE', Path.home() / '.cache/qoherent-ft'))
    root = cache / (family + ('-gpu-' if gpu else '-cpu-') + sha(lock)[:12])
    return root, lock, '3.11' if family == 'nanbeige' else '3.12'


def executable(root):
    return root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def setup(model, gpu=False, converter=False):
    if (gpu or converter) and (platform.system() != 'Linux' or platform.machine() != 'x86_64'):
        raise ValueError('GPU/converter locks target Linux x86_64; tokenizer prep works on this host')
    uv = shutil.which('uv')
    if not uv:
        from importlib.util import find_spec
        if find_spec('uv') is None:
            raise RuntimeError('Install uv first: python -m pip install uv==0.9.17')
        uv = [sys.executable, '-m', 'uv']
    else:
        uv = [uv]
    root, lock, version = environment(model, gpu, converter)
    root.parent.mkdir(parents=True, exist_ok=True)
    if not executable(root).exists():
        subprocess.run([*uv, 'venv', '--python', version, str(root)], check=True)
    command = [*uv, 'pip', 'sync', '--python', str(executable(root)), str(lock)]
    if gpu:
        command += ['--torch-backend', 'cu121' if profile(model)['runtime'] == 'nanbeige' else 'cu128']
    elif converter:
        command += ['--torch-backend', 'cpu']
    subprocess.run(command, check=True)
    # Core package is supplied via PYTHONPATH so legacy modules never become a dependency.
    probe = 'import torch,gguf,transformers; print(transformers.__version__)' if converter else 'import yaml,jsonschema,transformers; print(transformers.__version__)'
    subprocess.run([str(executable(root)), '-c', probe], check=True)
    return dict(environment=str(root), lock=sha(lock))


def launch(action, root, model, **options):
    gpu = action in ('check', 'train', 'export', 'probe')
    envroot, _, _ = environment(model, gpu)
    python = executable(envroot)
    if not python.exists():
        raise RuntimeError(f'Run qoherent-ft setup --model {model}' + (' --gpu' if gpu else '') + ' first')
    env = dict(os.environ, USE_HUB_KERNELS='NO')
    if gpu:
        from .reproducibility import worker_environment
        env = worker_environment(env)
    env.pop('PYTHONPATH', None)
    # Never expose the controller's entire site-packages to the isolated runtime:
    # Colab may already contain incompatible Torch/Transformers installations.
    args = [str(python), '-I', '-c', WORKER_BOOTSTRAP, str(PACKAGE), action, str(Path(root).resolve())]
    import json
    args.append(json.dumps(options))
    # Bound a worker even during a model download/validation/export operation.
    # This controls the process, not the cloud provider's billing.
    timeout = None
    if gpu:
        from .config import load
        from .common import read, write
        from .config import experiment_key
        from .prepare import inspect
        import time
        config = load(root)
        _, prepared = inspect(root)
        experiment = experiment_key(config, prepared)
        ledgerpath = Path(root) / 'execution.json'
        policy = {k: v for k, v in config['execution'].items() if k != 'allow_hardware_change'}
        if ledgerpath.exists():
            ledger = read(ledgerpath)
            if ledger['experiment'] != experiment or ledger['policy'] != policy:
                raise ValueError('GPU session settings/identity changed; initialize a new run')
        else:
            ledger = dict(experiment=experiment, started_epoch=time.time(), policy=policy)
            write(ledgerpath, ledger)
        timeout = config['execution']['max_hours'] * 3600 - (time.time() - ledger['started_epoch'])
        if timeout <= 0:
            raise TimeoutError('Carried-forward execution allowance exhausted')
    try:
        if gpu:
            run_group(args, env, timeout)
        else:
            subprocess.run(args, env=env, check=True)
    except subprocess.TimeoutExpired as error:
        status(root, 'failed', stage=action, error='Execution cap reached; worker stopped; VM billing continues')
        raise TimeoutError('Execution cap reached; worker stopped; manage VM manually') from error
    except KeyboardInterrupt:
        status(root, 'interrupted', stage=action, recovery='Resume from a complete checkpoint; execution allowance unchanged')
        raise


def run_group(args, env, timeout):
    """Kill the entire Linux worker group, including active exporters/backups."""
    import signal
    import time
    if os.name != 'posix':
        raise RuntimeError('GPU workers require Linux; use this host for CPU preparation')
    process = subprocess.Popen(args, env=env, start_new_session=True)
    try:
        code = process.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, args)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            time.sleep(.5)
            # The leader may already have exited while a child ignores SIGTERM.
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise


def verify_export(directory):
    """Standalone artifact validation uses its pinned runtime, capped at 10 min."""
    import json
    from .common import read, verified, checked
    from .reproducibility import worker_environment
    directory = Path(directory).resolve()
    marker = verified(directory / 'checksums.json')
    checked(directory, marker['files'])
    model = read(directory / 'inference.json')['profile']['name']
    python = executable(environment(model, True)[0])
    if not python.exists():
        raise RuntimeError(f'Run qoherent-ft setup --model {model} --gpu first')
    env = worker_environment(dict(os.environ, USE_HUB_KERNELS='NO'))
    env.pop('PYTHONPATH', None)
    args = [str(python), '-I', '-c', WORKER_BOOTSTRAP, str(PACKAGE), 'verify_export', str(directory), json.dumps({})]
    run_group(args, env, 600)


def software():
    from importlib.metadata import version, PackageNotFoundError
    result = dict(python=platform.python_version())
    for name in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate', 'tokenizers', 'huggingface_hub', 'Jinja2'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result
