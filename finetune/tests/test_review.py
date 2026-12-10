"""Regression cases found in the second review, including a CPU run lifecycle."""
import contextlib
import copy
import json
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from finetune.common import PACKAGE, read, seal, write
from finetune.config import initialize, experiment_key, validate
from finetune.data import canonical, ingest
from finetune.training import truncate_metrics
from finetune.reproducibility import POLICY, configure, worker_environment
from test_pipeline import qna, trace


class ReviewTests(unittest.TestCase):
    def test_deterministic_workspace_is_set_before_worker_startup(self):
        self.assertEqual(worker_environment({'CUBLAS_WORKSPACE_CONFIG':'wrong'})['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional Torch CPU tests require the extended test environment")
    def test_deterministic_policy_is_strict_and_checks_workspace(self):
        with patch('torch.cuda.is_available', return_value=True), patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'before startup'):
                configure()
        with patch('torch.cuda.is_available', return_value=True), patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG':':4096:8'}), \
             patch('torch.use_deterministic_algorithms') as enforce:
            self.assertEqual(configure(), POLICY)
            enforce.assert_called_once_with(True, warn_only=False)

    def test_worker_isolation_ignores_controller_pythonpath(self):
        import sys
        from finetune.runtime import WORKER_BOOTSTRAP
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'yaml.py').write_text("raise RuntimeError('CONTROLLER_DEPENDENCY_LEAK')")
            env = dict(os.environ, PYTHONPATH=str(root))
            result = subprocess.run([sys.executable, '-I', '-c', WORKER_BOOTSTRAP, str(PACKAGE), 'prepare', str(root / 'run'), '{}'],
                                    cwd=root, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('CONTROLLER_DEPENDENCY_LEAK', result.stderr)
            self.assertIn('config.yaml', result.stderr)
    def test_quantizer_inspection_uses_supported_dry_run(self):
        from finetune.exporting import quantizer_build
        def invoke(args, **kwargs):
            self.assertEqual(args[1], '--dry-run')
            self.assertFalse(Path(args[2]).exists())
            self.assertNotIn('--version', args)
            return subprocess.CompletedProcess(args, 1, 'build: 12020 (0ec4027a2)\nmissing file')
        with patch('finetune.exporting.subprocess.run', side_effect=invoke):
            self.assertIn('12020', quantizer_build('quantizer'))
        with patch('finetune.exporting.subprocess.run', return_value=subprocess.CompletedProcess([], 1, 'build: old')):
            with self.assertRaises(ValueError):
                quantizer_build('quantizer')
    def test_native_probe_rejects_partial_calls_and_preserves_strings(self):
        from finetune.parsing import calls
        from finetune.profiles import profile
        tools = [dict(type='function', function=dict(name='f', parameters=dict(type='object', properties=dict(value=dict(type='string')), required=['value'])))]
        text = '<tool_call><function=f><parameter=value>123</parameter></function></tool_call>'
        self.assertEqual(calls(text, profile('nanbeige-3b'), tools)[0]['arguments']['value'], '123')
        for name, text in [('qwen3-4b', '<tool_call>{"name":"f","arguments":{"value":"x"}}</tool_call><tool_call>'),
                           ('qwen3-4b', '<tool_call>[]</tool_call>'),
                           ('north-mini-code', '<|START_ACTION|>[{"tool_name":"f","parameters":{"value":"x"}}]<|END_ACTION|>')]:
            with self.assertRaises(ValueError):
                calls(text, profile(name), tools)

    def test_export_backed_up_and_corrupt_export_rejected(self):
        from finetune.storage import backup
        from finetune.common import files
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'run'
            initialize(root, 'qwen3-4b', qna='q.csv', remote='test:backup')
            export = root / 'export-hf'
            export.mkdir()
            (export / 'model').write_bytes(b'weight bytes')
            write(export / 'checksums.json', seal(dict(files=files(export))))
            def remote(*args):
                if args[0] == 'copy':
                    self.assertEqual((Path(args[1]) / 'export-hf/model').read_bytes(), b'weight bytes')
            with patch('finetune.storage.rclone', side_effect=remote):
                backup(root)
            (export / 'model').write_bytes(b'changed')
            with patch('finetune.storage.rclone') as remote, self.assertRaises(ValueError):
                backup(root)
            remote.assert_not_called()
    def test_packaged_build_metadata_matches_source(self):
        import tomllib
        self.assertEqual(tomllib.loads((PACKAGE / 'assets/project.toml').read_text()),
                         tomllib.loads((PACKAGE.parent / 'pyproject.toml').read_text()))

    def test_wheel_backup_does_not_need_parent_pyproject(self):
        from finetune.storage import backup
        import shutil
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            package = base / 'site-packages/finetune'
            (package / 'assets').mkdir(parents=True)
            shutil.copy2(PACKAGE / 'assets/project.toml', package / 'assets/project.toml')
            run = base / 'run'
            initialize(run, 'qwen3-4b', qna=base / 'q.jsonl', remote='test:backups')
            with patch('finetune.storage.PACKAGE', package), patch('finetune.storage.rclone') as remote:
                result = backup(run)
            self.assertEqual(remote.call_count, 3)
            self.assertIn('/snapshots/', result['remote'])

    def test_bad_trace_shapes_are_quarantined(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            path = base / 'q.jsonl'
            bad = [dict(id='a', messages=None), dict(id='b', messages=[None]),
                   dict(id='c', messages=[dict(role='assistant', content='', tool_calls=[None])]),
                   dict(qna(2), question_id=[])]
            path.write_text(''.join(json.dumps(r) + '\n' for r in [qna(1), *bad]))
            config = initialize(base / 'run', 'qwen3-4b', qna=path)
            data = base / 'data'
            data.mkdir()
            result = ingest(config, data)
            self.assertEqual(result['quarantined'], len(bad))

    def test_tool_trace_cannot_bypass_masks_via_qna_input(self):
        record = trace()
        record.pop('assistant_loss_mask')
        with self.assertRaisesRegex(ValueError, 'explicit'):
            canonical(record, {}, 'qna', 'Helpful')

    def test_empty_positive_assistant_is_not_usable_training(self):
        record = dict(id='empty', tools=[], messages=[dict(role='user', content='Hello'), dict(role='assistant', content=' ')])
        with self.assertRaisesRegex(ValueError, 'content or tool calls'):
            canonical(record, {}, 'qna', '')

    def test_metadata_rows_count_records_not_blank_lines(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            dataset = base / 'dataset'
            (dataset / 'metadata').mkdir(parents=True)
            record = dict(id='r1', tools=[], messages=[dict(role='user', content='Hi'), dict(role='assistant', content='Hello')])
            meta = dict(id='r1', row=1, kind='qna', split='train', group_id='g', assistant_loss_mask=[0, 1])
            (dataset / 'train.jsonl').write_text('\n' + json.dumps(record) + '\n')
            (dataset / 'metadata/train.jsonl').write_text('\n\n' + json.dumps(meta) + '\n')
            for path in ('validation.jsonl', 'metadata/validation.jsonl'):
                (dataset / path).write_text('')
            config = initialize(base / 'run', 'qwen3-4b', dataset=dataset)
            output = base / 'data'
            output.mkdir()
            self.assertEqual(ingest(config, output)['quarantined'], 0)

    def test_metrics_rewind_to_committed_update(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'metrics.jsonl'
            path.write_text('{"step":1}\n{"step":2}\n{"step":3}\n{"step":')
            truncate_metrics(temp, 2)
            self.assertEqual([json.loads(l)['step'] for l in path.read_text().splitlines()], [1, 2])

    def test_timeout_kills_descendants_after_leader_exits(self):
        from finetune.runtime import run_group
        process = Mock(pid=12345)
        process.wait.side_effect = [subprocess.TimeoutExpired('worker', 1), 0]
        with patch('finetune.runtime.os.name', 'posix'), patch('finetune.runtime.subprocess.Popen', return_value=process) as popen, \
             patch('os.killpg', create=True) as kill, patch('time.sleep'), patch('signal.SIGKILL', 9, create=True):
            with self.assertRaises(subprocess.TimeoutExpired):
                run_group(['worker'], {}, 1)
        self.assertEqual([c.args[1] for c in kill.call_args_list], [signal.SIGTERM, getattr(signal, 'SIGKILL', 9)])
        self.assertTrue(popen.call_args.kwargs['start_new_session'])

    def test_boolean_numeric_overrides_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            config = initialize(Path(temp) / 'run', 'qwen3-4b', qna='q.csv')
            for section, key in [('training', 'trace_fraction'), ('execution', 'hourly_usd')]:
                modified = copy.deepcopy(config)
                modified[section][key] = True
                with self.assertRaises(ValueError):
                    validate(modified)


class CpuLifecycleTests(unittest.TestCase):
    def test_probe_handles_native_batch_encoding(self):
        try:
            import torch
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest('Optional CPU Torch/tokenizer probe test')
        cache = Path(__file__).resolve().parents[3] / 'analysis/pipeline-validation-2026-12-09/native-templates/qwen3-4b'
        if not cache.exists():
            self.skipTest('Provide local pinned Qwen tokenizer')
        tokenizer = AutoTokenizer.from_pretrained(cache, local_files_only=True)
        generated = tokenizer.encode('<tool_call>{"name":"echo","arguments":{"text":"READY"}}</tool_call>', add_special_tokens=False)
        outer = self
        class Model:
            device = torch.device('cpu')
            def generate(self, *, input_ids, attention_mask, **kwargs):
                outer.assertTrue(torch.is_tensor(input_ids))
                outer.assertEqual(input_ids.shape, attention_mask.shape)
                return torch.cat([input_ids, torch.tensor([generated])], dim=1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'run'
            config = initialize(root, 'qwen3-4b', qna='q.csv')
            write(root / 'export-hf/checksums.json', seal(dict(files={})))
            from finetune.profiles import profile
            write(root / 'export-hf/inference.json', dict(profile=profile('qwen3-4b')))
            with patch('finetune.exporting.inspect', return_value=(config, {})), \
                 patch('transformers.AutoTokenizer.from_pretrained', return_value=tokenizer), \
                 patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=Model()):
                from finetune.exporting import probe, verify_export
                result = probe(root)
                # A teammate receives only this export, not the private project.
                with patch('finetune.exporting.inspect', side_effect=AssertionError('No training project allowed')):
                    self.assertTrue(verify_export(root / 'export-hf')['valid_native_tool_call'])
                generated = tokenizer.encode('<tool_call>{"name":"echo","arguments":{"text":"WRONG"}}</tool_call>', add_special_tokens=False)
                with self.assertRaisesRegex(RuntimeError, 'native tool probe failed'):
                    verify_export(root / 'export-hf')
                declared = profile('qwen3-4b')
                declared['revision'] = 'unapproved'
                write(root / 'export-hf/inference.json', dict(profile=declared))
                with self.assertRaisesRegex(ValueError, 'pinned model/template'):
                    verify_export(root / 'export-hf')
            self.assertTrue(result['valid_native_tool_call'])

    def test_interrupted_training_resume_matches_uninterrupted(self):
        try:
            import torch
            import peft
            from safetensors.torch import load_file, save_file
        except ImportError:
            self.skipTest('Optional CPU Torch/PEFT lifecycle dependencies')
        from finetune import training
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_B = torch.nn.Parameter(torch.randn(3))
            def save_pretrained(self, directory, **kwargs):
                Path(directory).mkdir(parents=True, exist_ok=True)
                save_file({'lora_B': self.lora_B.detach().cpu()}, str(Path(directory) / 'adapter_model.safetensors'))
        class Corpus:
            def __init__(self, root):
                self.closed = False
            def ids(self, split='train', kind=None):
                return [str(i) for i in range(5)] if split == 'train' else []
            def get(self, rid):
                return {'id': rid, 'target': int(rid) / 10}
            def close(self):
                self.closed = True
        def fake_loss(model, row, p):
            return ((model.lora_B - row['target']) * torch.rand_like(model.lora_B)).square().mean()
        def restore(model, values):
            with torch.no_grad():
                model.lora_B.copy_(values['lora_B'])
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            base = Path(temp)
            hardware = {'test': 'CPU simulation, no CUDA execution'}
            software = {'test': 'fixed'}
            configs = {}
            prepared = {'identity': 'synthetic'}
            for name in ('baseline', 'interrupted'):
                root = base / name
                config = initialize(root, 'qwen3-4b', qna=base / 'q.jsonl')
                config['training'].update(epochs=None, max_steps=4, gradient_accumulation=2, checkpoint_steps=1)
                configs[root] = config
                write(root / 'check.json', seal(dict(experiment=experiment_key(config, prepared), hardware=hardware,
                                                    software=software, reproducibility=POLICY.copy(), passed_epoch=time.time())))
            stack.enter_context(patch('finetune.training.inspect', side_effect=lambda root: (configs[Path(root)], prepared)))
            stack.enter_context(patch('finetune.training.Corpus', Corpus))
            stack.enter_context(patch('finetune.training.software', return_value=software))
            stack.enter_context(patch('finetune.backends.model.hardware', return_value=hardware))
            stack.enter_context(patch('finetune.backends.model.load', side_effect=lambda *a: (Tiny(), {'test': True})))
            stack.enter_context(patch('finetune.backends.model.loss', side_effect=fake_loss))
            stack.enter_context(patch('peft.set_peft_model_state_dict', side_effect=restore))
            stack.enter_context(patch('torch.autocast', side_effect=lambda *a, **k: contextlib.nullcontext()))
            for name, value in [('manual_seed_all', None), ('get_rng_state_all', []), ('set_rng_state_all', None),
                                ('memory_allocated', 0), ('max_memory_allocated', 0)]:
                stack.enter_context(patch('torch.cuda.' + name, return_value=value))
            training.train(base / 'baseline')
            original = training.checkpoint
            def crash_after_commit(*args):
                path = original(*args)
                if args[-2]['step'] == 2:
                    raise RuntimeError('Simulated interruption after durable checkpoint')
                return path
            with patch('finetune.training.checkpoint', side_effect=crash_after_commit), self.assertRaisesRegex(RuntimeError, 'Simulated'):
                training.train(base / 'interrupted')
            self.assertFalse((base / 'interrupted/result.json').exists())
            training.train(base / 'interrupted', resume=True)
            a = load_file(str(base / 'baseline/checkpoints/step-00000004/adapter/adapter_model.safetensors'))
            b = load_file(str(base / 'interrupted/checkpoints/step-00000004/adapter/adapter_model.safetensors'))
            self.assertTrue(torch.equal(a['lora_B'], b['lora_B']))
            metrics = [json.loads(line)['step'] for line in (base / 'interrupted/metrics.jsonl').read_text().splitlines()]
            self.assertEqual(metrics, [1, 2, 3, 4])
