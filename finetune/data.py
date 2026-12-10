"""Streaming ingestion with an on-disk provenance/split index. Never repairs answers."""
import csv
import itertools
import json
import sqlite3
from functools import lru_cache
from pathlib import Path

from .common import PACKAGE, identity, read, sha


class Conflict(ValueError):
    """A provenance/leakage error blocks the whole dataset, not just one row."""


@lru_cache(maxsize=1)
def validator():
    from jsonschema import Draft202012Validator
    return Draft202012Validator(read(PACKAGE / 'schemas/record.json'))


@lru_cache(maxsize=64)
def validate_tools(serialized):
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError
    tools = json.loads(serialized)
    names = [t['function']['name'] for t in tools]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate tool schema names')
    for tool in tools:
        try:
            Draft202012Validator.check_schema(tool['function']['parameters'])
        except SchemaError as error:
            raise ValueError('Invalid tool parameter schema: ' + error.message) from error


def sources(config):
    inputs = config['inputs']
    if inputs['dataset']:
        base = Path(inputs['dataset'])
        for split in ('train', 'validation', 'test'):
            path, meta = base / f'{split}.jsonl', base / f'metadata/{split}.jsonl'
            if not path.exists():
                if split == 'test':
                    continue
                raise FileNotFoundError(path)
            yield path, meta, split, None
    else:
        for kind in ('qna', 'traces'):
            if inputs[kind]:
                yield Path(inputs[kind]), None, None, 'trace' if kind == 'traces' else kind


def source_hashes(config):
    result = {}
    for path, meta, _, _ in sources(config):
        result[str(path)] = sha(path)
        if meta:
            result[str(meta)] = sha(meta)
    if config['inputs']['dataset']:
        reserved = Path(config['inputs']['dataset']) / 'evaluation/reserved_question_ids.jsonl'
        if reserved.exists():
            result[str(reserved)] = sha(reserved)
    return result


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        if path.suffix.lower() == '.csv':
            for n, row in enumerate(csv.DictReader(stream), 2):
                yield n, row, None
        else:
            for n, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield n, json.loads(line), None
                    except (ValueError, TypeError) as error:
                        yield n, None, f'Invalid JSON: {error}'


def canonical(raw, metadata, kind, system):
    if not isinstance(raw, dict):
        raise ValueError('Record must be an object')
    meta = dict(metadata or {})
    if 'messages' in raw:
        record = {k: raw[k] for k in ('id', 'messages', 'tools') if k in raw}
        record.setdefault('tools', [])
        kind = meta.get('kind', kind or raw.get('kind'))
    else:
        if kind != 'qna' or not all(isinstance(raw.get(k), str) and raw[k].strip() for k in ('question', 'answer')):
            raise ValueError('Q&A requires nonempty question and answer strings')
        record = dict(id=raw.get('id') or identity([raw['question'], raw['answer']]), tools=[],
                      messages=[dict(role='system', content=system), dict(role='user', content=raw['question']),
                                dict(role='assistant', content=raw['answer'])])
    if not isinstance(record.get('id'), str) or not record['id']:
        raise ValueError('Each structured record needs a nonempty string id')
    # Normalize JSON argument strings to objects; do not alter tool names/values.
    record = json.loads(json.dumps(record, allow_nan=False))
    if not isinstance(record.get('messages'), list) or any(not isinstance(m, dict) for m in record['messages']):
        raise ValueError('messages must be a list of objects')
    for message in record.get('messages', []):
        if 'tool_calls' in message and (not isinstance(message['tool_calls'], list) or
                any(not isinstance(c, dict) or not isinstance(c.get('function'), dict) for c in message['tool_calls'])):
            raise ValueError('tool_calls must contain function objects')
        for call in message.get('tool_calls', []):
            args = call.get('function', {}).get('arguments')
            if isinstance(args, str):
                call['function']['arguments'] = json.loads(args)
    validator().validate(record)
    messages = record['messages']
    if record['tools'] or any(m['role'] == 'tool' or m.get('tool_calls') for m in messages):
        kind = 'trace'
    kind = kind or 'qna'
    validate_tools(json.dumps(record['tools'], sort_keys=True))
    if not messages or not any(m['role'] == 'user' for m in messages):
        raise ValueError('Conversation needs a user turn')
    mask = meta.get('assistant_loss_mask', raw.get('assistant_loss_mask'))
    if mask is None:
        if kind == 'trace':
            raise ValueError('Structured traces require explicit assistant_loss_mask')
        mask = [int(m['role'] == 'assistant') for m in messages]
    if not isinstance(mask, list) or len(mask) != len(messages) or any(type(x) not in (int, bool) or x not in (0, 1) for x in mask):
        raise ValueError('assistant_loss_mask must contain one 0/1 per message')
    if any(x and m['role'] != 'assistant' for x, m in zip(mask, messages)) or not any(mask):
        raise ValueError('Loss mask must supervise at least one assistant, and no other role')
    if any(x and not m['content'].strip() and not m.get('tool_calls') for x, m in zip(mask, messages)):
        raise ValueError('Positive assistant turns need content or tool calls')
    pending, seen = set(), set()
    tool_names = {t['function']['name'] for t in record['tools']}
    for message in messages:
        role = message['role']
        if role in ('assistant', 'user') and pending:
            raise ValueError('Tool responses missing before next conversational turn')
        if message.get('tool_calls') and role != 'assistant':
            raise ValueError('Only assistant messages may call tools')
        for call in message.get('tool_calls', []):
            if call['id'] in seen or call['function']['name'] not in tool_names:
                raise ValueError('Repeated tool id or tool absent from schema')
            seen.add(call['id'])
            pending.add(call['id'])
        if role == 'tool':
            ref = message.get('tool_call_id')
            if ref not in pending:
                raise ValueError('Unpaired/duplicate tool result')
            pending.remove(ref)
    if pending:
        raise ValueError('Conversation ends with unanswered tool calls')
    if kind not in ('qna', 'trace'):
        raise ValueError('kind must be qna or trace')
    group = meta.get('group_id', raw.get('group_id', record['id']))
    if not isinstance(group, str) or not group:
        raise ValueError('group_id must be a nonempty string')
    split = meta.get('split', raw.get('split')) or None
    if split not in (None, 'train', 'validation', 'test'):
        raise Conflict('Invalid supplied split')
    question_id = meta.get('question_id', raw.get('question_id'))
    lane = meta.get('quality_lane', raw.get('quality_lane', 'core'))
    if question_id is not None and not isinstance(question_id, str):
        raise ValueError('question_id must be a string or null')
    if not isinstance(lane, str) or not lane:
        raise ValueError('quality_lane must be a nonempty string')
    return record, dict(kind=kind, group_id=group, split=split, assistant_loss_mask=mask,
                        question_id=question_id, quality_lane=lane)


def ingest(config, destination):
    # Closing the disk index on rejection is essential on Windows as well as for
    # bounded file-descriptor use in repeated preparation attempts.
    from contextlib import ExitStack
    with ExitStack() as stack:
        return _ingest(config, destination, stack)


def _ingest(config, destination, stack):
    """Use disk for bodies/indices. Duplicate/group connected components stay together."""
    destination = Path(destination)
    db = sqlite3.connect(destination / 'records.sqlite')
    stack.callback(db.close)
    db.executescript('''CREATE TABLE records (id TEXT PRIMARY KEY, digest TEXT, gid TEXT, split TEXT,
        kind TEXT, record TEXT, meta TEXT, excluded TEXT); CREATE INDEX digests ON records(digest);
        CREATE INDEX record_groups ON records(gid);
        CREATE TABLE groups(gid TEXT PRIMARY KEY, parent TEXT NOT NULL, split TEXT);
        CREATE TABLE bodies(digest TEXT PRIMARY KEY, gid TEXT, mask TEXT);
        CREATE TABLE ids(id TEXT PRIMARY KEY, digest TEXT);''')
    report = dict(read=0, quarantined=0, excluded=0, duplicates=0, counts={})
    protected = set(config['data']['reserved_ids'])
    if config['inputs']['dataset']:
        reserved = Path(config['inputs']['dataset']) / 'evaluation/reserved_question_ids.jsonl'
        if reserved.exists():
            for _, value, error in rows(reserved):
                if error or not isinstance(value, dict) or not isinstance(value.get('id'), str):
                    raise Conflict('Malformed reserved-question manifest')
                protected.add(value['id'])
    excluded = set(config['data']['exclude_ids'])

    def find(gid):
        while True:
            parent, split = db.execute('SELECT parent,split FROM groups WHERE gid=?', (gid,)).fetchone()
            if parent == gid:
                return gid, split
            gid = parent

    def union(a, b):
        a, sa = find(a)
        b, sb = find(b)
        if sa and sb and sa != sb:
            raise Conflict('Exact duplicates/groups cross supplied splits')
        if a != b:
            parent, child = sorted((a, b))
            db.execute('UPDATE groups SET parent=? WHERE gid=?', (parent, child))
            db.execute('UPDATE groups SET split=? WHERE gid=?', (sa or sb, parent))

    with (destination / 'review.jsonl').open('w', encoding='utf-8') as review:
        def decision(path, line, reason, category, rid=None):
            report[category] += 1
            review.write(json.dumps(dict(source=str(path), line=line, id=rid, reason=reason, category=category)) + '\n')
        for path, meta_path, supplied_split, kind in sources(config):
            metadata_rows = rows(meta_path) if meta_path else None
            iterator = itertools.zip_longest(rows(path), metadata_rows) if metadata_rows is not None else ((r, None) for r in rows(path))
            for ordinal, (row, sidecar) in enumerate(iterator, 1):
                if row is None or (meta_path and sidecar is None):
                    raise Conflict(f'Metadata row count differs: {path}')
                line, raw, error = row
                report['read'] += 1
                meta = sidecar[1] if sidecar else {}
                if meta_path and (error or sidecar[2] or not isinstance(meta, dict) or not isinstance(raw, dict)
                                  or meta.get('id') != raw.get('id') or meta.get('row') != ordinal
                                  or meta.get('split') != supplied_split):
                    raise Conflict(f'Metadata/provenance mismatch: {path}:{line}')
                try:
                    if error:
                        raise ValueError(error)
                    record, info = canonical(raw, meta, kind, config['data']['system_prompt'])
                except Conflict:
                    raise
                except (ValueError, TypeError, KeyError) as exc:
                    decision(path, line, str(exc), 'quarantined')
                    continue
                except Exception as exc:
                    from jsonschema.exceptions import ValidationError
                    if not isinstance(exc, ValidationError):
                        raise
                    decision(path, line, exc.message, 'quarantined')
                    continue
                rid, gid, split = record['id'], info['group_id'], info['split']
                info.update(source_path=str(path), source_line=line)
                body = json.dumps(record, ensure_ascii=False, sort_keys=True)
                if any(c in body for c in config['data']['canaries']):
                    raise Conflict(f'Benchmark canary present: {rid}')
                if split != 'test' and ({rid, info['question_id']} & protected):
                    raise Conflict(f'Reserved evaluation item in development/training: {rid}')
                digest = identity({k: v for k, v in record.items() if k != 'id'})
                old = db.execute('SELECT digest FROM ids WHERE id=?', (rid,)).fetchone()
                if old and old[0] != digest:
                    raise Conflict(f'Same id has different content: {rid}')
                db.execute('INSERT OR IGNORE INTO ids VALUES (?,?)', (rid, digest))
                db.execute('INSERT OR IGNORE INTO groups VALUES (?,?,?)', (gid, gid, split))
                root, previous_split = find(gid)
                if split and previous_split and split != previous_split:
                    raise Conflict(f'Group crosses supplied splits: {gid}')
                if split:
                    db.execute('UPDATE groups SET split=? WHERE gid=?', (split, root))
                existing = db.execute('SELECT gid,mask FROM bodies WHERE digest=?', (digest,)).fetchone()
                mask = json.dumps(info['assistant_loss_mask'])
                if existing:
                    if existing[1] != mask:
                        raise Conflict('Duplicate content has conflicting loss masks')
                    union(gid, existing[0])
                    if {rid, info['question_id']} & excluded or info['quality_lane'] != 'core':
                        alias_reason = 'policy exclusion' if info['quality_lane'] == 'core' else 'non-core/recovery duplicate'
                        db.execute('UPDATE records SET excluded=coalesce(excluded,?) WHERE digest=?', (alias_reason, digest))
                    decision(path, line, 'Exact duplicate (group joined)', 'duplicates', rid)
                    continue
                db.execute('INSERT INTO bodies VALUES (?,?,?)', (digest, gid, mask))
                reason = 'policy exclusion' if {rid, info['question_id']} & excluded else None
                if info['quality_lane'] != 'core':
                    reason = 'non-core/recovery data: separate experiment required'
                db.execute('INSERT INTO records VALUES (?,?,?,?,?,?,?,?)',
                           (rid, digest, gid, split, info['kind'], body, json.dumps(info), reason))
                if report['read'] % 1000 == 0:
                    db.commit()
        # Connected components have stable minimum group ID, irrespective of input order.
        for (gid,) in db.execute('SELECT gid FROM groups'):
            root, split = find(gid)
            if split is None:
                split = 'validation' if int(identity([config['data']['seed'], root])[:16], 16) / 2**64 < config['data']['validation_fraction'] else 'train'
            db.execute('UPDATE records SET gid=?, split=? WHERE gid=?', (root, split, gid))
        if config['data']['preset'] == 'qoherent':
            # The frozen handoff protects benchmark/dev neighbours from TRAINING;
            # its supplied validation/test records remain available for diagnostics.
            db.execute("UPDATE records SET excluded=NULL WHERE split!='train' AND excluded='policy exclusion'")
        db.execute("UPDATE records SET excluded=NULL WHERE split!='train' AND excluded LIKE 'non-core/recovery%'")
        for rid, metadata, reason in db.execute('SELECT id,meta,excluded FROM records WHERE excluded IS NOT NULL ORDER BY id'):
            info = json.loads(metadata)
            decision(info['source_path'], info['source_line'], reason, 'excluded', rid)
        db.commit()
    db.close()
    return report
