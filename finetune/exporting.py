"""Fresh-base merge and pinned GGUF conversion, plus an honest functional probe."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .common import checked, files, identity, read, seal, sha, verified, write
from .config import experiment_key
from .prepare import inspect
from .profiles import profile
from .runtime import software
from .training import completed

LLAMA_COMMIT = '0ec4027a2'


def quantizer_build(quantizer):
    # b12020's quantizer has no --version flag. A dry-run against an intentionally
    # missing input prints its build identity before reporting the missing file.
    with tempfile.TemporaryDirectory(prefix='qoherent-quantizer-check-') as temp:
        result = subprocess.run([str(quantizer), '--dry-run', str(Path(temp) / 'missing.gguf'), 'Q8_0'],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if '12020' not in result.stdout or LLAMA_COMMIT not in result.stdout:
        raise ValueError('Quantizer binary must match b12020/0ec4027a2')
    return result.stdout


def export(root, format='hf', quant='Q8_0', llama_source=None, quantizer=None):
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    root = Path(root)
    config, manifest = inspect(root)
    p = profile(config['model'])
    result = verified(root / 'result.json')
    experiment = experiment_key(config, manifest)
    if result['experiment'] != experiment:
        raise ValueError('Result belongs to a different experiment')
    target = root / ('export-hf' if format == 'hf' else 'export-' + quant.lower())
    if target.exists():
        raise FileExistsError('Export already exists; verify it or choose the other format')
    checkpoints = completed(root, experiment)
    step = result['best_step'] or result['step']
    selected = next((path for n, path, _ in checkpoints if n == step), None)
    if selected is None:
        raise ValueError('Selected complete checkpoint missing')
    if shutil.disk_usage(root).free < p['export_disk_gib'] * 2**30:
        raise RuntimeError(f"Export needs approximately {p['export_disk_gib']} GiB free disk")
    import psutil
    if psutil.virtual_memory().available < p['export_ram_gib'] * 2**30:
        raise RuntimeError(f"Fresh-base merge needs approximately {p['export_ram_gib']} GiB available host RAM")
    if format == 'gguf':
        from .runtime import environment, executable
        converter_env, converter_lock, _ = environment(config['model'], converter=True)
        converter_python = executable(converter_env)
        if not converter_python.exists():
            raise RuntimeError(f"Run setup --model {config['model']} --converter first")
        if not llama_source or not quantizer:
            raise ValueError('GGUF requires --llama-source and --quantizer from pinned llama.cpp b12020 (0ec4027a2)')
        commit = subprocess.check_output(['git', '-C', llama_source, 'rev-parse', 'HEAD'], text=True).strip()
        if not commit.startswith(LLAMA_COMMIT):
            raise ValueError('Use the pinned llama.cpp source revision')
        build = quantizer_build(quantizer)
    temporary = Path(tempfile.mkdtemp(prefix='export-', suffix='.partial', dir=root))
    try:
        merged = temporary / 'model'
        snapshot = Path(snapshot_download(p['repo'], revision=p['revision']))
        kwargs = dict(trust_remote_code=p['trust_remote_code'], low_cpu_mem_usage=True)
        if p['backend'] == 'north':
            kwargs.update(device_map={'': 'cpu'}, attn_implementation='sdpa', experts_implementation='eager', use_kernels=False)
        kwargs['torch_dtype' if p['backend'] == 'nanbeige' else 'dtype'] = getattr(torch, p['dtype'])
        base = AutoModelForCausalLM.from_pretrained(snapshot, **kwargs)
        model = PeftModel.from_pretrained(base, selected / 'adapter').merge_and_unload(safe_merge=True)
        model.save_pretrained(merged, safe_serialization=True, max_shard_size='2GB')
        del model, base
        import gc
        gc.collect()
        # Original physical-layer configuration is critical for Nanbeige's loops.
        shutil.copy2(snapshot / 'config.json', merged / 'config.json')
        for path in snapshot.glob('*.py'):
            shutil.copy2(path, merged / path.name)
        if (snapshot / 'generation_config.json').exists():
            shutil.copy2(snapshot / 'generation_config.json', merged / 'generation_config.json')
        for path in (root / 'prepared/tokenizer').iterdir():
            if path.is_file():
                shutil.copy2(path, merged / path.name)
        shutil.copy2(root / 'prepared/template.jinja', merged / 'chat_template.jinja')
        shutil.copytree(selected / 'adapter', temporary / 'adapter')
        shutil.copytree(root / 'prepared/tokenizer', temporary / 'tokenizer')
        shutil.copy2(root / 'prepared/template.jinja', temporary / 'template.jinja')
        write(temporary / 'inference.json', dict(profile=p, context=config['data']['context'],
                                                template_options=p['template_options'], tool_parser=p['tool_parser'],
                                                generation_prompt=True, benchmark='Use teammate full evaluation pipeline'))
        if format == 'gguf':
            converter = Path(llama_source) / 'convert_hf_to_gguf.py'
            # Conversion never mutates the model's training runtime.
            intermediate = temporary / 'unquantized.gguf'
            subprocess.run([str(converter_python), str(converter), str(merged), '--outfile', str(intermediate), '--outtype', 'bf16' if p['dtype'] == 'bfloat16' else 'f16'], check=True)
            subprocess.run([quantizer, str(intermediate), str(temporary / ('model-' + quant + '.gguf')), quant], check=True)
            intermediate.unlink()
            shutil.rmtree(merged)
        write(temporary / 'provenance.json', dict(experiment=experiment, prepared=manifest['identity'],
                reproducibility=read(root / 'run.json')['reproducibility'],
                source_hashes=list(manifest['source'].values()), training=config['training'], profile=p, software=software(),
                selected_step=step, selection=result['selection'], quantization=quant if format == 'gguf' else None,
                llama_commit=LLAMA_COMMIT if format == 'gguf' else None,
                converter_lock_sha256=sha(converter_lock) if format == 'gguf' else None,
                quantizer_sha256=sha(quantizer) if format == 'gguf' else None,
                qualification='experimental; not a quality score; run probe and teammate benchmark'))
        write(temporary / 'checksums.json', seal(dict(files=files(temporary))))
        temporary.rename(target)
        return dict(export=str(target), selected_step=step, next='probe (HF) then teammate full benchmark; GGUF reload in pinned llama-server')
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def probe(root):
    """Synthetic, no execution of generated tools and no accuracy claims."""
    config, _ = inspect(root)
    return verify_export(Path(root) / 'export-hf', expected_model=config['model'])


def verify_export(directory, expected_model=None):
    """Verify a standalone HF handoff without its private training project."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    directory = Path(directory)
    manifest = verified(directory / 'checksums.json')
    checked(directory, manifest['files'])
    declared = read(directory / 'inference.json')['profile']
    p = profile(declared['name'])
    if expected_model is not None and p['name'] != expected_model:
        raise ValueError('Export profile does not match project')
    if any(declared.get(k) != p[k] for k in ('repo', 'revision', 'backend', 'template_options')):
        raise ValueError('Export profile differs from pinned model/template settings')
    tokenizer = AutoTokenizer.from_pretrained(directory / 'model', trust_remote_code=p['trust_remote_code'])
    tools = [dict(type='function', function=dict(name='echo', description='Echo the given text unchanged.',
                parameters=dict(type='object', properties=dict(text=dict(type='string')), required=['text'])))]
    messages = [dict(role='user', content='Call echo with text READY. Output only the tool call.')]
    inputs = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                tokenize=True, return_tensors='pt', return_dict=True, **p['template_options'])
    model = AutoModelForCausalLM.from_pretrained(directory / 'model', trust_remote_code=p['trust_remote_code'],
                    device_map='auto', **{'torch_dtype' if p['backend'] == 'nanbeige' else 'dtype': getattr(torch, p['dtype'])})
    with torch.no_grad():
        output = model.generate(**inputs.to(model.device), do_sample=False, max_new_tokens=256)
    text = tokenizer.decode(output[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=False)
    from .parsing import calls
    report = dict(generated=text, reload_and_generate=True, benchmark_score=None, task='synthetic echo READY',
                  note='Synthetic functionality probe only; no tool executed; target server still needs qualification')
    try:
        parsed = calls(text, p, tools)
        if parsed != [dict(name='echo', arguments=dict(text='READY'))]:
            raise ValueError('Echo probe did not return exactly the requested argument')
        report.update(tool_calls=parsed, valid_native_tool_call=True)
    except (ValueError, TypeError, KeyError) as error:
        report.update(valid_native_tool_call=False, parse_error=str(error))
    write(directory / 'probe.json', report)
    if not report['valid_native_tool_call']:
        raise RuntimeError('HF generation succeeded but native tool probe failed; inspect probe.json before handoff')
    return report
