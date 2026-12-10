"""Atomic preparation, full-conversation context policy, signed review artifacts."""
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

from .common import PACKAGE, checked, files, identity, read, seal, verified, write
from .config import load, preparation_key
from .data import ingest, source_hashes
from .profiles import profile


def prepare(root, tokenizer=None):
    from .serialization import encode
    root = Path(root)
    config = load(root)
    destination = root / 'prepared'
    if destination.exists():
        raise FileExistsError('Prepared run is immutable; init a new run for changed inputs')
    staging = Path(tempfile.mkdtemp(prefix='prepare-', suffix='.partial', dir=root))
    db = index = None
    try:
        before = source_hashes(config)
        report = ingest(config, staging)
        write(staging / 'report.json', report)
        p = profile(config['model'])
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(p['repo'], revision=p['revision'], use_fast=True,
                                                      trust_remote_code=p['trust_remote_code'])
        if not tokenizer.is_fast:
            raise ValueError('Native masking requires a fast tokenizer with offsets')
        template = (PACKAGE / 'assets/nanbeige42.jinja').read_text(encoding='utf-8') if p['backend'] == 'nanbeige' else tokenizer.chat_template
        if not isinstance(template, str):
            raise ValueError('Profile must choose a single explicit native template')
        tokenizer.chat_template = template
        tokenizer.save_pretrained(staging / 'tokenizer')
        (staging / 'template.jinja').write_text(template, encoding='utf-8')
        db = sqlite3.connect(staging / 'records.sqlite')
        index = sqlite3.connect(staging / 'encoded.sqlite')
        index.execute('CREATE TABLE items (id TEXT PRIMARY KEY, split TEXT, kind TEXT, offset INTEGER, length INTEGER, tokens INTEGER)')
        report.update(over_context=0, serialized=0, tool_outputs_capped=0)
        with (staging / 'encoded.jsonl').open('wb') as output, (staging / 'review.jsonl').open('a', encoding='utf-8') as review:
            for rid, gid, split, kind, raw, metadata in db.execute('SELECT id,gid,split,kind,record,meta FROM records WHERE excluded IS NULL ORDER BY id'):
                if split == 'test':
                    continue
                record, meta = json.loads(raw), json.loads(metadata)
                meta.update(group_id=gid, split=split)
                if config['data']['tool_output_cap']:
                    from .toolcap import truncate_tool_output
                    for message in record['messages']:
                        if message['role'] == 'tool':
                            shortened = truncate_tool_output(message['content'], config['data']['tool_output_cap'])
                            report['tool_outputs_capped'] += shortened != message['content']
                            message['content'] = shortened
                # Serialization errors are adapter bugs, never silently quarantined.
                row = encode(record, meta, tokenizer, p, template)
                length = len(row['input_ids'])
                if length > config['data']['context']:
                    report['over_context'] += 1
                    review.write(json.dumps(dict(id=rid, reason='whole conversation exceeds context', tokens=length, category='over_context')) + '\n')
                    continue
                payload = (json.dumps(row, separators=(',', ':')) + '\n').encode()
                index.execute('INSERT INTO items VALUES (?,?,?,?,?,?)', (rid, split, kind, output.tell(), len(payload), length))
                output.write(payload)
                key = split + '_' + kind
                report['counts'][key] = report['counts'].get(key, 0) + 1
                report['serialized'] += 1
        index.commit()
        index.close()
        db.close()
        write(staging / 'report.json', report)
        if not sum(n for k, n in report['counts'].items() if k.startswith('train_')):
            raise ValueError('No eligible training records; inspect inputs/splits/context')
        if source_hashes(config) != before:
            raise ValueError('Sources changed during preparation')
        # Keep originals at their source, not duplicated in handoffs/checkpoints.
        (staging / 'records.sqlite').unlink()
        write(staging / 'report.json', report)
        manifest = seal(dict(preparation=preparation_key(config), source=before, report=report, files=files(staging)))
        write(staging / 'manifest.json', manifest)
        staging.rename(destination)
        return manifest
    finally:
        if index is not None:
            index.close()
        if db is not None:
            db.close()
        if staging.exists():
            failure = root / 'preparation-failure'
            failure.mkdir(exist_ok=True)
            for name in ('review.jsonl', 'report.json'):
                if (staging / name).exists():
                    shutil.copy2(staging / name, failure / name)
            shutil.rmtree(staging)


def inspect(root, require_accept=True):
    root = Path(root)
    config = load(root)
    manifest = verified(root / 'prepared/manifest.json')
    if preparation_key(config) != manifest['preparation']:
        raise ValueError('Preparation settings/code changed; initialize a new run')
    checked(root / 'prepared', manifest['files'])
    report = manifest['report']
    needs_review = any(report.get(k, 0) for k in ('quarantined', 'excluded', 'duplicates', 'over_context', 'tool_outputs_capped'))
    if require_accept and needs_review:
        if not (root / 'accepted.json').exists() or read(root / 'accepted.json')['prepared'] != manifest['identity']:
            raise ValueError('Review prepared/report.json and review.jsonl, then run accept --reviewed')
    return config, manifest


class Corpus:
    def __init__(self, root):
        self.path = Path(root) / 'prepared'
        self.db = sqlite3.connect(self.path / 'encoded.sqlite')
        self.stream = (self.path / 'encoded.jsonl').open('rb')

    def ids(self, split='train', kind=None):
        query = 'SELECT id FROM items WHERE split=?'
        args = [split]
        if kind:
            query += ' AND kind=?'
            args.append(kind)
        return [r[0] for r in self.db.execute(query + ' ORDER BY id', args)]

    def get(self, rid):
        offset, length = self.db.execute('SELECT offset,length FROM items WHERE id=?', (rid,)).fetchone()
        self.stream.seek(offset)
        return json.loads(self.stream.read(length))

    def longest(self):
        return self.get(self.db.execute("SELECT id FROM items WHERE split='train' ORDER BY tokens DESC,id LIMIT 1").fetchone()[0])

    def close(self):
        self.stream.close()
        self.db.close()
