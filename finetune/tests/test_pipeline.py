"""CPU acceptance tests; deliberately no mocked claim of GPU qualification."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import yaml
from finetune.common import checked, files, identity, read, seal, verified, write
from finetune.config import initialize, load, validate, experiment_key
from finetune.data import Conflict, canonical, ingest
from finetune.prepare import Corpus, inspect, prepare
from finetune.profiles import profile
from finetune.training import budget, completed, schedule


def qna(n, **extra):
    return dict(id=f'q{n}', question=f'Question {n}', answer=f'Answer {n}', **extra)


def trace():
    return dict(id='trace', tools=[dict(type='function', function=dict(name='lookup', description='Lookup', parameters=dict(type='object', properties={})))],
                assistant_loss_mask=[0, 0, 1, 0, 1], messages=[dict(role='system', content='Helpful'),
                dict(role='user', content='Lookup'), dict(role='assistant', content='', tool_calls=[dict(id='x', type='function', function=dict(name='lookup', arguments='{}'))]),
                dict(role='tool', content='42', tool_call_id='x'), dict(role='assistant', content='42')])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def config(self, records):
        path = self.root / 'qna.jsonl'
        path.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
        return initialize(self.root / 'run', 'qwen3-4b', qna=path)

    def ingest(self, records):
        config = self.config(records)
        dest = self.root / 'ingested'
        dest.mkdir()
        return config, ingest(config, dest), dest

    def test_malformed_quarantined_and_masks_preserved(self):
        r = trace()
        r['assistant_loss_mask'][2] = 0
        record, meta = canonical(r, {}, 'trace', 'Helpful')
        self.assertEqual(meta['assistant_loss_mask'], [0, 0, 0, 0, 1])
        self.assertEqual(record['messages'][2]['tool_calls'][0]['function']['arguments'], {})
        with self.assertRaisesRegex(ValueError, 'explicit'):
            r.pop('assistant_loss_mask')
            canonical(r, {}, 'trace', 'Helpful')
        _, report, _ = self.ingest([qna(1), dict(question='Broken')])
        self.assertEqual(report['quarantined'], 1)

    def test_tool_pairing(self):
        r = trace()
        r['messages'][3]['tool_call_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            canonical(r, {}, 'trace', '')

    def test_duplicate_across_splits_blocks(self):
        a, b = qna(1, split='train'), qna(1, split='test')
        b['id'] = 'alias'
        with self.assertRaises(Conflict):
            self.ingest([a, b])

    def test_group_across_splits_blocks(self):
        with self.assertRaises(Conflict):
            self.ingest([qna(1, group_id='g', split='train'), qna(2, group_id='g', split='validation')])

    def test_same_id_changed_blocks(self):
        b = qna(2)
        b['id'] = 'q1'
        with self.assertRaises(Conflict):
            self.ingest([qna(1), b])

    def test_reservation_canary(self):
        c = self.config([qna(1)])
        d = self.root / 'data'
        d.mkdir()
        c['data']['reserved_ids'] = ['q1']
        with self.assertRaises(Conflict):
            ingest(c, d)
        d2 = self.root / 'data2'
        d2.mkdir()
        c['data']['reserved_ids'] = []
        c['data']['canaries'] = ['Question 1']
        with self.assertRaises(Conflict):
            ingest(c, d2)

    def test_group_determinism_duplicate_join(self):
        a = qna(1, group_id='z')
        b = dict(a, id='alias', group_id='a')
        _, report, destination = self.ingest([a, b, qna(2, group_id='z')])
        self.assertEqual(report['duplicates'], 1)
        db = sqlite3.connect(destination / 'records.sqlite')
        self.assertEqual(len(set(db.execute('SELECT gid,split FROM records'))), 1)
        db.close()

    def test_atomic_manifests_and_checkpoint_corruption(self):
        run = self.root / 'run'
        partial = run / 'checkpoints/step-00000002.partial'
        partial.mkdir(parents=True)
        self.assertEqual(completed(run, 'exp'), [])
        committed = run / 'checkpoints/step-00000001'
        committed.mkdir()
        (committed / 'weights').write_bytes(b'original')
        write(committed / 'complete.json', seal(dict(experiment='exp', step=1, files=files(committed))))
        self.assertEqual(completed(run, 'exp')[0][0], 1)
        (committed / 'weights').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            completed(run, 'exp')

    def test_elapsed_budget_never_resets(self):
        config = self.config([qna(1)])
        config['execution']['max_hours'] = 1
        self.assertEqual(budget(dict(started_epoch=100), config, now=3700), 0)
        self.assertLess(budget(dict(started_epoch=100), config, now=4000), 0)

    def test_default_schedule_all_once_and_resume_suffix(self):
        class Fake:
            def ids(self, split='train', kind=None):
                return list(map(str, range(101))) if kind is None else list(map(str, range(0 if kind == 'qna' else 50, 50 if kind == 'qna' else 101)))
        config = self.config([qna(1)])
        a = schedule(Fake(), config['training'], 0)
        self.assertEqual(len(a), len(set(a)))
        self.assertEqual(set(a), set(map(str, range(101))))
        self.assertEqual(a[48:], schedule(Fake(), config['training'], 0)[48:])
        self.assertNotEqual(a, schedule(Fake(), config['training'], 1))

    def test_interruptible_requires_remote_and_bad_configs(self):
        c = self.config([qna(1)])
        c['execution']['interruptible'] = True
        with self.assertRaises(ValueError):
            validate(c)
        c['execution']['interruptible'] = False
        c['training']['learning_rate'] = float('nan')
        with self.assertRaises(ValueError):
            validate(c)

    def test_backup_failure_no_completion_marker(self):
        c = self.config([qna(1)])
        c['storage']['remote'] = 'test:backup'
        (self.root / 'run/config.yaml').write_text(yaml.safe_dump(c))
        from finetune.storage import backup
        calls = []
        def fake(*args):
            calls.append(args)
            if args[0] == 'check':
                raise RuntimeError('Connection lost')
        with patch('finetune.storage.rclone', fake), self.assertRaises(RuntimeError):
            backup(self.root / 'run')
        self.assertFalse(any(a[0] == 'copyto' for a in calls))
        self.assertFalse((self.root / 'run/last-backup.json').exists())

    def test_restore_and_path_traversal_guard(self):
        from finetune.storage import backup, restore
        c = self.config([qna(1)])
        c['storage']['remote'] = 'test:backup'
        (self.root / 'run/config.yaml').write_text(yaml.safe_dump(c))
        remotes = self.root / 'remote'
        def fake(command, source, dest, *args):
            import shutil
            source = remotes / source.split(':', 1)[1] if isinstance(source, str) and source.startswith('test:') else Path(source)
            dest = remotes / dest.split(':', 1)[1] if isinstance(dest, str) and dest.startswith('test:') else Path(dest)
            if command == 'copy':
                shutil.copytree(source, dest, dirs_exist_ok=True)
            elif command == 'copyto':
                shutil.copy2(source, dest)
            elif command == 'check':
                self.assertEqual(files(source), files(dest))
        with patch('finetune.storage.rclone', fake):
            result = backup(self.root / 'run')
            restore(result['remote'], self.root / 'restored')
        self.assertEqual(load(self.root / 'restored'), c)
        self.assertTrue((self.root / 'restored/pipeline-code/finetune/cli.py').exists())
        with self.assertRaises(ValueError):
            checked(self.root, {'../escape': 'x'})

    def test_cli_no_torch_import(self):
        code = "from finetune.cli import main; import sys; main(['doctor']); assert 'torch' not in sys.modules"
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_probe_parsers_validate_calls(self):
        from finetune.parsing import calls
        tools = [dict(type='function', function=dict(name='lookup', parameters=dict(type='object', properties=dict(signal=dict(type='string')), required=['signal'])))]
        cases = {
            'nanbeige-3b': '<tool_call><function=lookup><parameter=signal>FM</parameter></function></tool_call>',
            'north-mini-code': '<|START_ACTION|>[{"tool_call_id":"0","tool_name":"lookup","parameters":{"signal":"FM"}}]<|END_ACTION|>',
            'qwen3-4b': '<tool_call>{"name":"lookup","arguments":{"signal":"FM"}}</tool_call>',
            'llama31-8b': '<|python_tag|>{"name":"lookup","parameters":{"signal":"FM"}}<|eom_id|>',
        }
        for name,text in cases.items():
            self.assertEqual(calls(text, profile(name), tools), [dict(name='lookup', arguments=dict(signal='FM'))])
            with self.assertRaises(ValueError):
                calls(text.replace('lookup', 'unknown'), profile(name), tools)
        with self.assertRaises(ValueError):
            calls('I could use lookup here', profile('qwen3-4b'), tools)

    def test_recovery_heldout_preserved_training_separate(self):
        _, report, destination = self.ingest([qna(1, split='train', quality_lane='recovery'), qna(2, split='validation', quality_lane='recovery'), qna(3, split='train')])
        self.assertEqual(report['excluded'], 1)
        db = sqlite3.connect(destination / 'records.sqlite')
        self.assertIsNone(db.execute("SELECT excluded FROM records WHERE id='q2'").fetchone()[0])
        self.assertIsNotNone(db.execute("SELECT excluded FROM records WHERE id='q1'").fetchone()[0])
        db.close()

    @unittest.skipUnless(os.environ.get('QOHERENT_FT_SCALE_TEST'), 'Set QOHERENT_FT_SCALE_TEST=1 for 100k acceptance')
    def test_100000_streaming(self):
        path = self.root / 'qna.jsonl'
        with path.open('w') as stream:
            for n in range(100000):
                stream.write(json.dumps(qna(n)) + '\n')
        c = initialize(self.root / 'run', 'qwen3-4b', qna=path)
        d = self.root / 'ingested'
        d.mkdir()
        result = ingest(c, d)
        self.assertEqual(result['read'], 100000)
        db = sqlite3.connect(d / 'records.sqlite')
        self.assertEqual(db.execute('SELECT COUNT(*) FROM records').fetchone()[0], 100000)
        db.close()


if __name__ == '__main__':
    unittest.main()
