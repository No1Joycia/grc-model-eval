"""Offline pinned-tokenizer checks; no weights, no GPU, no network."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from finetune.common import read, write
from finetune.config import initialize
from finetune.prepare import Corpus, inspect, prepare
from finetune.profiles import profile
from finetune.serialization import encode
from test_pipeline import qna, trace

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    'north-mini-code': ROOT.parent / 'analysis/north-preparation-2026-12-08/tokenizer',
    'nanbeige-3b': ROOT / 'dataset/nanbeige_sft_first/prepared-v2/tokenizer',
    'qwen3-4b': ROOT.parent / 'analysis/pipeline-validation-2026-12-09/native-templates/qwen3-4b',
    'qwen3-8b': ROOT.parent / 'analysis/pipeline-validation-2026-12-09/native-templates/qwen3-8b',
}
PATHS = {**DEFAULTS, **json.loads(os.environ.get('QOHERENT_FT_TOKENIZERS', '{}'))}


class NativeTests(unittest.TestCase):
    def tokenizer(self, name):
        if not Path(PATHS.get(name, '/missing')).exists():
            self.skipTest('Provide pinned local tokenizer path with QOHERENT_FT_TOKENIZERS JSON')
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest('Install tokenizer CPU runtime to test native serialization')
        return AutoTokenizer.from_pretrained(PATHS[name], local_files_only=True)

    def template(self, name, tokenizer):
        return (ROOT / 'finetune/assets/nanbeige42.jinja').read_text(encoding='utf-8') if name == 'nanbeige-3b' else tokenizer.chat_template

    def exercise(self, name):
        tokenizer = self.tokenizer(name)
        template = self.template(name, tokenizer)
        r = trace()
        mask = r.pop('assistant_loss_mask')
        r['messages'][2]['tool_calls'][0]['function']['arguments'] = {}
        meta = dict(assistant_loss_mask=mask, split='train', kind='trace', group_id='g', source_set='test')
        encoded = encode(r, meta, tokenizer, profile(name), template)
        masked = encode(r, dict(meta, assistant_loss_mask=[0, 0, 0, 0, 1]), tokenizer, profile(name), template)
        self.assertEqual(encoded['input_ids'], masked['input_ids'])
        self.assertGreater(sum(x != -100 for x in encoded['labels']), sum(x != -100 for x in masked['labels']))
        if name == 'north-mini-code' and (ROOT / 'north/encode.py').exists():
            from north.encode import encode as golden
            expected = golden(r, meta, tokenizer, template)
            self.assertEqual(encoded['input_ids'], expected['input_ids'])
            self.assertEqual(encoded['labels'], expected['labels'])

    def test_north_native_tool_mask_golden(self):
        self.exercise('north-mini-code')

    def test_nanbeige_native_tool_mask(self):
        self.exercise('nanbeige-3b')

    def test_qwen4_native_tool_mask(self):
        self.exercise('qwen3-4b')

    def test_qwen8_native_tool_mask(self):
        self.exercise('qwen3-8b')

    def test_real_prepare_quarantine_review_and_corruption(self):
        tokenizer = self.tokenizer('qwen3-4b')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'q.jsonl'
            source.write_text(''.join(json.dumps(qna(i, split='train' if i < 3 else 'validation')) + '\n' for i in range(5)) + '{broken json\n')
            run = root / 'run'
            initialize(run, 'qwen3-4b', qna=source)
            manifest = prepare(run, tokenizer=tokenizer)
            self.assertEqual(manifest['report']['counts'], dict(train_qna=3, validation_qna=2))
            with self.assertRaisesRegex(ValueError, 'Review'):
                inspect(run)
            write(run / 'accepted.json', dict(prepared=manifest['identity']))
            inspect(run)
            corpus = Corpus(run)
            self.assertEqual(len(corpus.ids()), 3)
            self.assertEqual(corpus.get('q1')['id'], 'q1')
            corpus.close()
            with (run / 'prepared/encoded.jsonl').open('a') as stream:
                stream.write('tampering')
            with self.assertRaises(ValueError):
                inspect(run)

    def test_long_conversations_excluded_without_truncation(self):
        import yaml
        tokenizer = self.tokenizer('qwen3-4b')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'q.jsonl'
            source.write_text(json.dumps(qna(1, split='train')) + '\n' + json.dumps(dict(qna(2, split='train'), answer='Long answer. ' * 1000)) + '\n')
            run = root / 'run'
            config = initialize(run, 'qwen3-4b', qna=source)
            config['data']['context'] = 256
            (run / 'config.yaml').write_text(yaml.safe_dump(config))
            manifest = prepare(run, tokenizer)
            self.assertEqual(manifest['report']['over_context'], 1)
            corpus = Corpus(run)
            self.assertEqual(corpus.ids(), ['q1'])
            corpus.close()
            self.assertEqual(source.read_text().count('Long answer.'), 1000)


class ChunkedLossTests(unittest.TestCase):
    def test_chunked_loss_and_gradient_equal_full_logits(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Optional CPU Torch validation')
        from finetune.backends.model import loss
        torch.manual_seed(42)
        class Native(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(20, 8)
                self.lm_head = torch.nn.Linear(8, 20)
                self.model = self.Backbone(self.embed)
            class Backbone:
                def __init__(self, embed):
                    self.embed = embed
                def __call__(self, input_ids, **kwargs):
                    from types import SimpleNamespace
                    return SimpleNamespace(last_hidden_state=self.embed(input_ids))
            def get_base_model(self):
                return self
        model = Native()
        ids = torch.tensor([[1,2,3,4,5]])
        labels = torch.tensor([[-100,-100,3,-100,5]])
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        row = dict(input_ids=ids[0].tolist(), labels=labels[0].tolist())
        with patch('finetune.backends.model.batch', return_value=batch):
            actual = loss(model, row, profile('qwen3-4b'))
        actual.backward()
        gradients = {n: p.grad.clone() for n,p in model.named_parameters()}
        model.zero_grad()
        logits = model.lm_head(model.embed(ids))[:, :-1]
        expected = torch.nn.functional.cross_entropy(logits.reshape(-1,20), labels[:,1:].reshape(-1))
        expected.backward()
        self.assertTrue(torch.allclose(actual, expected))
        for n,p in model.named_parameters():
            self.assertTrue(torch.allclose(gradients[n], p.grad, atol=1e-6), n)
