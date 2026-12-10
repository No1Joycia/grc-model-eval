"""One deterministic loop; complete atomic checkpoints and carried-forward budgets."""
import contextlib
import json
import math
from pathlib import Path
import random
import shutil
import time

from .common import checked, files, identity, read, seal, status, verified, write
from .config import experiment_key
from .prepare import Corpus, inspect
from .profiles import profile
from .runtime import software
from .reproducibility import POLICY, configure


def schedule(corpus, recipe, epoch):
    ids = corpus.ids()
    random.Random(recipe['seed'] + epoch).shuffle(ids)
    fraction = recipe['trace_fraction']
    if fraction is None:
        return ids
    pools = {k: corpus.ids(kind=k) for k in ('trace', 'qna')}
    wanted_trace = round(len(ids) * fraction)
    counts = dict(trace=wanted_trace, qna=len(ids) - wanted_trace)
    result = []
    rng = random.Random(recipe['seed'] + epoch)
    for kind, count in counts.items():
        if count and not pools[kind]:
            raise ValueError('Mixture requests an absent category')
        while count:
            cycle = pools[kind].copy()
            rng.shuffle(cycle)
            result.extend(cycle[:count])
            count -= min(count, len(cycle))
    rng.shuffle(result)
    return result


def completed(root, experiment):
    paths = []
    for path in (Path(root) / 'checkpoints').glob('step-*'):
        if path.name.endswith('.partial') or not (path / 'complete.json').exists():
            continue
        marker = verified(path / 'complete.json')
        if marker['experiment'] != experiment:
            raise ValueError('Checkpoint belongs to a different experiment')
        checked(path, marker['files'])
        paths.append((marker['step'], path, marker))
    return sorted(paths)


def budget(run, config, now=None):
    used = (time.time() if now is None else now) - run['started_epoch']
    return config['execution']['max_hours'] * 3600 - used


def truncate_metrics(root, step):
    """Discard metrics from updates lost after the last committed checkpoint."""
    import os
    path = Path(root) / 'metrics.jsonl'
    if not path.exists():
        return
    temporary = path.with_suffix('.partial')
    with path.open(encoding='utf-8') as source, temporary.open('w', encoding='utf-8') as output:
        for line in source:
            try:
                metric = json.loads(line)
            except ValueError:
                continue  # An interrupted final metric write is not a checkpoint.
            if metric['step'] <= step:
                output.write(json.dumps(metric) + '\n')
    os.replace(temporary, path)


def checkpoint(root, model, optimizer, scheduler, scaler, state, experiment):
    import torch
    target = Path(root) / 'checkpoints' / f"step-{state['step']:08d}"
    if target.exists():
        raise FileExistsError('Checkpoint step already committed')
    temporary = target.with_name(target.name + '.partial')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    model.save_pretrained(temporary / 'adapter', safe_serialization=True)
    torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                    rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), python=random.getstate(), state=state),
               temporary / 'training.pt')
    # Ensure all data has reached the OS before the completion marker/rename.
    import os
    for path in temporary.rglob('*'):
        if path.is_file():
            with path.open('r+b') as handle:
                os.fsync(handle.fileno())
    marker = seal(dict(experiment=experiment, step=state['step'], state=state,
                       reproducibility=POLICY.copy(), files=files(temporary)))
    write(temporary / 'complete.json', marker)
    temporary.rename(target)
    candidates = completed(root, experiment)
    keep = {p for _, p, _ in candidates[-2:]}
    if state.get('best_step') is not None:
        keep.add(Path(root) / 'checkpoints' / f"step-{state['best_step']:08d}")
    for _, path, _ in candidates:
        if path not in keep:
            shutil.rmtree(path)
    return target


def evaluation(model, corpus, p, config, deadline):
    import torch
    from .backends.model import loss
    result = {}
    model.eval()
    try:
        with torch.no_grad(), torch.autocast('cuda', dtype=getattr(torch, p['dtype'])):
            for kind in ('qna', 'trace'):
                ids = corpus.ids('validation', kind)
                ids.sort(key=lambda rid: identity([config['data']['seed'], rid]))
                values = []
                for rid in ids[:config['data']['validation_per_kind']]:
                    if time.time() >= deadline:
                        raise TimeoutError('Execution cap reached during validation; resume from last checkpoint')
                    value = loss(model, corpus.get(rid), p).item()
                    if not math.isfinite(value):
                        raise RuntimeError('Nonfinite validation loss')
                    values.append(value)
                if values:
                    result[kind] = sum(values) / len(values)
        result['mean_present_kinds'] = sum(result.values()) / len(result) if result else None
        return result
    finally:
        model.train()


def check(root):
    """Real full-context optimization and saved-adapter reload; training still fresh."""
    import torch
    reproducibility = configure()
    from .backends.model import hardware, load, loss
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    import tempfile
    config, manifest = inspect(root)
    root = Path(root)
    p = profile(config['model'])
    hw = hardware(p)
    experiment = experiment_key(config, manifest)
    started = time.time()
    status(root, 'preflight_loading', experiment=experiment)
    model, coverage = load(p, config['training'])
    corpus = Corpus(root)
    row = corpus.longest()
    # Test the configured context, even if today's corpus has shorter records.
    context = config['data']['context']
    repeated = max(1, math.ceil(context / len(row['input_ids'])))
    row = dict(row, input_ids=(row['input_ids'] * repeated)[:context], labels=(row['labels'] * repeated)[:context])
    if not any(x != -100 for x in row['labels'][1:]):
        raise ValueError('Full-context memory probe has no targets')
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=config['training']['learning_rate'])
    scaler = torch.amp.GradScaler('cuda', enabled=p['dtype'] == 'float16')
    selected = [(n, v) for n, v in model.named_parameters() if v.requires_grad and 'lora_B' in n]
    before = [v.detach().clone() for _, v in selected]
    model.train()
    torch.cuda.reset_peak_memory_stats()
    status(root, 'preflight_full_context', tokens=context)
    with torch.autocast('cuda', dtype=getattr(torch, p['dtype'])):
        value = loss(model, row, p)
    if not torch.isfinite(value):
        raise RuntimeError('Nonfinite preflight loss')
    scaler.scale(value).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['max_grad_norm'])
    if not torch.isfinite(norm):
        raise RuntimeError('Nonfinite preflight gradients')
    scaler.step(optimizer)
    scaler.update()
    if not any(not torch.equal(v, old) for (_, v), old in zip(selected, before)):
        raise RuntimeError('Preflight optimizer made no adapter update')
    with tempfile.TemporaryDirectory(dir=root, suffix='.partial') as temp:
        model.save_pretrained(temp, safe_serialization=True)
        weights = load_file(str(Path(temp) / 'adapter_model.safetensors'))
        set_peft_model_state_dict(model, weights)
        # Verify exact adapter bytes after PEFT's name translation.
        from peft import get_peft_model_state_dict
        current = get_peft_model_state_dict(model)
        if set(current) != set(weights) or any(not torch.equal(current[k].cpu(), weights[k]) for k in weights):
            raise RuntimeError('Adapter save/reload mismatch')
    marker = seal(dict(experiment=experiment, hardware=hw, software=software(), coverage=coverage,
                       reproducibility=reproducibility,
                       peak_gib=torch.cuda.max_memory_allocated() / 2**30, seconds=time.time() - started,
                       context=context, loss=value.item(), passed_epoch=time.time()))
    if config['execution']['interruptible']:
        from .storage import backup
        backup(root)
    write(root / 'check.json', marker)
    status(root, 'preflight_passed', **marker)
    corpus.close()
    return marker


def train(root, resume=False):
    import torch
    reproducibility = configure()
    from .backends.model import hardware, load, loss
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    root = Path(root)
    config, manifest = inspect(root)
    recipe = config['training']
    p = profile(config['model'])
    experiment = experiment_key(config, manifest)
    hw, sw = hardware(p), software()
    preflight = verified(root / 'check.json')
    if preflight.get('reproducibility') != reproducibility:
        raise ValueError('Fresh check required for the deterministic execution policy')
    if (root / 'restored.json').exists() and preflight['passed_epoch'] <= read(root / 'restored.json')['epoch']:
        raise ValueError('Restored project requires a new check on this machine')
    if (preflight['experiment'] != experiment or preflight['hardware'] != hw or preflight['software'] != sw
            or time.time() - preflight['passed_epoch'] > 24 * 3600):
        raise ValueError('Run a fresh check for these exact inputs, settings, hardware and runtime')
    if (root / 'result.json').exists():
        raise ValueError('Training already completed; export it or initialize a new experiment')
    runpath = root / 'run.json'
    if runpath.exists():
        if not resume:
            raise ValueError('Existing run requires explicit train --resume')
        run = read(runpath)
        if run['experiment'] != experiment or run['software'] != sw or run.get('reproducibility') != reproducibility:
            raise ValueError('Training identity/software changed; refuse resume')
        if run['hardware'] != hw and not config['execution']['allow_hardware_change']:
            raise ValueError('Hardware changed; set allow_hardware_change and rerun check')
        if run['execution'] != {k: v for k, v in config['execution'].items() if k != 'allow_hardware_change'}:
            raise ValueError('Execution budget/price/interruptible policy cannot change during a run')
    else:
        if resume:
            raise ValueError('No run to resume; use train for a fresh run')
        original_start = read(root / 'execution.json')['started_epoch'] if (root / 'execution.json').exists() else time.time()
        run = dict(experiment=experiment, software=sw, hardware=hw, started_epoch=original_start,
                   reproducibility=reproducibility,
                   execution={k: v for k, v in config['execution'].items() if k != 'allow_hardware_change'})
        write(runpath, run)
    if budget(run, config) <= 60:
        raise TimeoutError('Carried-forward execution allowance exhausted; no GPU model loaded')
    checkpoints = completed(root, experiment)
    if any(marker.get('reproducibility') != reproducibility for _, _, marker in checkpoints):
        raise ValueError('Checkpoint numerical policy differs; start a new experiment')
    if resume and not checkpoints:
        raise ValueError('No complete checkpoint exists; initialize a fresh experiment instead of restarting silently')
    if not resume and checkpoints:
        raise ValueError('Unexpected existing checkpoints')
    if config['execution']['interruptible']:
        from .storage import backup
        backup(root)  # Verify the CURRENT destination before loading/using GPU.
    import socket
    with (root / 'attempts.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(started_epoch=time.time(), host=socket.gethostname(), hardware=hw,
                                    experiment=experiment, resume=resume, original_start=run['started_epoch'])) + '\n')
    corpus = Corpus(root)
    n = len(corpus.ids())
    steps_epoch = math.ceil(n / recipe['gradient_accumulation'])
    total_steps = recipe['max_steps'] or steps_epoch * recipe['epochs']
    random.seed(recipe['seed'])
    torch.manual_seed(recipe['seed'])
    torch.cuda.manual_seed_all(recipe['seed'])
    status(root, 'training_loading', experiment=experiment)
    model, coverage = load(p, recipe)
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=recipe['learning_rate'])
    warmup = round(total_steps * recipe['warmup_ratio'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / max(1, warmup),
                                max(0., (total_steps - step) / max(1, total_steps - warmup))))
    scaler = torch.amp.GradScaler('cuda', enabled=p['dtype'] == 'float16')
    state = dict(step=0, epoch=0, cursor=0, best=None, best_step=None)
    if checkpoints:
        if not resume:
            raise ValueError('Unexpected existing checkpoints')
        _, latest, _ = checkpoints[-1]
        set_peft_model_state_dict(model, load_file(str(latest / 'adapter/adapter_model.safetensors')))
        # Only verified locally-created checkpoint bytes are loaded. torch pickle
        # includes Python RNG state; never restore an untrusted backup destination.
        saved = torch.load(latest / 'training.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        state = saved['state']
        torch.set_rng_state(saved['rng'])
        torch.cuda.set_rng_state_all(saved['cuda'])
        random.setstate(saved['python'])
        truncate_metrics(root, state['step'])
    else:
        # An interruption during the first 25 steps can now recover from step 0.
        checkpoint(root, model, optimizer, scheduler, scaler, state, experiment)
        if config['storage']['remote']:
            from .storage import backup
            backup(root)
    deadline = run['started_epoch'] + config['execution']['max_hours'] * 3600
    last_checkpoint = time.monotonic()
    train_started, starting_step = time.monotonic(), state['step']
    model.train()
    scheduled_epoch, ids = None, None
    try:
        while state['step'] < total_steps:
            if scheduled_epoch != state['epoch']:
                ids = schedule(corpus, recipe, state['epoch'])
                scheduled_epoch = state['epoch']
            if state['cursor'] >= len(ids):
                state['epoch'] += 1
                state['cursor'] = 0
                continue
            if time.time() >= deadline - 60:
                raise TimeoutError('Execution cap reached; resume requires remaining allowance')
            group = ids[state['cursor']:state['cursor'] + recipe['gradient_accumulation']]
            optimizer.zero_grad(set_to_none=True)
            values = []
            for rid in group:
                if time.time() >= deadline:
                    raise TimeoutError('Execution cap reached mid-step; previous complete checkpoint retained')
                with torch.autocast('cuda', dtype=getattr(torch, p['dtype'])):
                    value = loss(model, corpus.get(rid), p)
                if not torch.isfinite(value):
                    raise RuntimeError('Nonfinite training loss')
                scaler.scale(value / len(group)).backward()
                values.append(value.item())
                status(root, 'training', step=state['step'], total_steps=total_steps, record=rid,
                       gpu_allocated_gib=torch.cuda.memory_allocated() / 2**30, remaining_hours=budget(run, config) / 3600)
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe['max_grad_norm'])
            if not torch.isfinite(norm):
                raise RuntimeError('Nonfinite training gradients')
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            state['step'] += 1
            state['cursor'] += len(group)
            at_end = state['cursor'] == len(ids) or state['step'] == total_steps
            metrics = dict(step=state['step'], train_loss=sum(values) / len(values), epoch=state['epoch'], records=len(group))
            if at_end:
                metrics['validation'] = evaluation(model, corpus, p, config, deadline)
                score = metrics['validation']['mean_present_kinds']
                if score is not None and (state['best'] is None or score < state['best']):
                    state.update(best=score, best_step=state['step'])
            with (root / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(metrics) + '\n')
            if at_end or state['step'] % recipe['checkpoint_steps'] == 0 or time.monotonic() - last_checkpoint > recipe['checkpoint_minutes'] * 60:
                checkpoint(root, model, optimizer, scheduler, scaler, state, experiment)
                if config['storage']['remote']:
                    from .storage import backup
                    backup(root)  # Failure stops training before any more unbacked work.
                last_checkpoint = time.monotonic()
            elapsed = time.monotonic() - train_started
            eta = elapsed / (state['step'] - starting_step) * (total_steps - state['step'])
            status(root, 'training', **metrics, total_steps=total_steps, training_eta_seconds=eta,
                   gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30, remaining_hours=budget(run, config) / 3600)
        result = seal(dict(experiment=experiment, step=state['step'], best_step=state['best_step'],
                           selection='best validation loss across present categories' if state['best_step'] else 'last; no validation category',
                           coverage=coverage, completed_epoch=time.time()))
        write(root / 'result.json', result)
        if config['storage']['remote']:
            from .storage import backup
            backup(root)
        status(root, 'completed', **result)
        return result
    finally:
        corpus.close()
