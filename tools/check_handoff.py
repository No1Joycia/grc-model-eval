"""CPU-only consistency checks for the source-checkout teammate handoff."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from finetune.common import code_identity
from finetune.config import initialize


def check():
    qualification = json.loads((ROOT / 'reports/pipeline-validation/qualification.json').read_text())
    assert code_identity() == qualification['runtime_code_fingerprint'], 'Runtime changed: reassess the qualification claims.'
    manifest = json.loads((ROOT / 'models/final-nanbeige/manifest.json').read_text())
    template = ROOT / manifest['inference']['native_template']
    assert hashlib.sha256(template.read_bytes()).hexdigest() == manifest['inference']['template_sha256']
    metrics = json.loads((ROOT / 'reports/model-development/metrics.json').read_text())
    source = metrics['artifacts']['nanbeige-final']
    assert source['steps'] == manifest['training']['optimizer_steps'] == 308
    assert source['model']['identity'] == manifest['provenance']['historical_artifact_identity']
    for export in manifest['exports']:
        assert source['model']['files'][export['file']] == export['sha256']
        assert re.fullmatch('[0-9a-f]{64}', export['sha256']) and export['bytes'] > 0
    # Resolve links in the new entry documentation; legacy documents remain historical.
    paths = [ROOT / 'README.md', ROOT / 'finetune/VALIDATION.md']
    paths += [ROOT / 'docs' / (name + '.md') for name in ('quickstart','data','historical-workflows','reproduction','testing','evaluation-handoff','teammate-handoff')]
    paths += list((ROOT / 'reports').glob('*/README.md'))
    for path in paths:
        for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            if '://' in link or link.startswith('#'):
                continue
            assert (path.parent / link.split('#')[0]).exists(), (path, link)
    notebook = json.loads((ROOT / 'colab/finetune_models.ipynb').read_text())
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'notebook-cell-{i}', 'exec')
            assert cell['outputs'] == [] and cell['execution_count'] is None
    # Execute the notebook init/guards without network, setup, GPU or preparation.
    with tempfile.TemporaryDirectory() as temp:
        calls = []
        ns = {'Path': Path, 'REPO': ROOT}
        exec(''.join(notebook['cells'][4]['source']), ns)
        ns['RUN'] = Path(temp) / 'smoke'
        def ft(*args):
            calls.append(args[0])
            if args[0] == 'init':
                initialize(ns['RUN'], ns['MODEL'], ns['QNA'], ns['TRACES'], ns['DATASET'], ns['PRESET'], ns['REMOTE'], ns['INTERRUPTIBLE'])
            elif args[0] == 'prepare':
                p = ns['RUN'] / 'prepared'; p.mkdir()
                (p / 'report.json').write_text('{}')
        ns['ft'] = ft
        init_code = ''.join(notebook['cells'][8]['source'])
        with contextlib.redirect_stdout(io.StringIO()):
            exec(init_code, ns)
        cfg = yaml.safe_load((ns['RUN'] / 'config.yaml').read_text())
        assert cfg['training']['epochs'] is None and cfg['training']['max_steps'] == 2
        assert cfg['data']['context'] == 16384 and cfg['data']['validation_per_kind'] == 1
        for field in ('MAX_STEPS', 'CHECKPOINT_STEPS', 'CONTEXT', 'VALIDATION_PER_KIND'):
            before = ns[field]; ns[field] += 1; count = len(calls)
            try:
                exec(init_code, ns)
            except AssertionError:
                pass
            else:
                raise AssertionError('Notebook silently reused changed ' + field)
            assert len(calls) == count, 'Mismatch reached runtime setup'
            ns[field] = before
        # Execute disabled GPU/train/export cells and inspect their requested calls.
        calls.clear()
        for i in (10,12,14,16):
            exec(''.join(notebook['cells'][i]['source']), ns)
        assert calls == ['status'], calls
    # Check verifier acceptance and rejection with tiny synthetic bytes; never a GPU load.
    spec = importlib.util.spec_from_file_location('model_verifier', ROOT / 'tools/verify_final_model.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as temp:
        p = Path(temp) / 'test.gguf'; p.write_bytes(b'synthetic')
        test_manifest = {'exports':[{'file':p.name,'bytes':9,'sha256':hashlib.sha256(b'synthetic').hexdigest()}]}
        module.verify(p, test_manifest)
        p.write_bytes(b'corrupted')
        try:
            module.verify(p, test_manifest)
        except ValueError:
            pass
        else:
            raise AssertionError('Verifier accepted wrong same-size bytes')
    print('Handoff checks passed: provenance, template, links, notebook defaults/guards and artifact verifier.')


if __name__ == '__main__':
    check()
