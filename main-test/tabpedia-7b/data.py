"""Direct image + original question baseline. No strategy framework imports."""
import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parent

OFFICIAL_PROTOCOL = 'official-v1'


def official_coverage(rows):
    counts = Counter(r['task_type'] for r in rows)
    return {'protocol': OFFICIAL_PROTOCOL, 'scope': 'TQA only; not full MMTab-eval',
            'evaluated_tasks': ['TQA'], 'eligible_samples': counts.get('TQA', 0),
            'annotation_samples': len(rows),
            'unmapped_tasks': {k: v for k, v in sorted(counts.items()) if k != 'TQA'},
            'reason': 'No reviewed native mapping to the MMTab output contract. '
                      'Unmapped tasks are not zero-score predictions.'}


def official_question(row):
    question = row.get('original_query')
    if not isinstance(question, str) or not question.strip() or question == 'None':
        raise ValueError('Missing original_query: ' + row['item_id'])
    if row['dataset_name'] == 'TabMCQ' or row.get('original_query_type') == 'TABMWP_multi_choice':
        # Choices are question data, not a custom response-format instruction.
        # They are absent from original_query; preserve the exact supplied suffix.
        raw = row['input']
        if raw.count(question) != 1:
            raise ValueError('Ambiguous TabMCQ question boundary: ' + row['item_id'])
        suffix = raw.split(question, 1)[1].strip().split('\n\n', 1)[0]
        if row.get('original_query_type') == 'TABMWP_multi_choice':
            suffix = suffix.splitlines()[0]
        suffix = re.sub(r'^Options:\s*', '', suffix)
        pattern = r'(?:^|\s)(\([A-Za-z1-9]\))\s' if suffix.startswith('(') else r'(?:^|\s)([A-Za-z1-9]\.)\s'
        labels = re.findall(pattern, suffix)
        valid = any(labels == [fmt.format(c) for c in alphabet[:len(labels)]]
                    for alphabet in ['123456789', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz']
                    for fmt in ['{}.', '({})'])
        if len(labels) < 2 or not valid or 'JSON' in suffix:
            raise ValueError('Unrecognized multiple-choice options: ' + row['item_id'])
        question += '\n' + suffix
    if '<image>' in question:
        raise ValueError('original_query already contains an image marker: ' + row['item_id'])
    return question


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def request(url, body=None, timeout=30):
    raw = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=raw, headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def health(cfg):
    for endpoint in cfg['endpoints']:
        data = request(endpoint + '/models')
        assert cfg['served_model'] in [r['id'] for r in data['data']], (endpoint, data)
        print('READY', endpoint, flush=True)


def prepare(cfg, mode, per_group):
    root = Path(cfg['data_root'])
    annotation = root / cfg['annotation']
    data = annotation.read_bytes()
    rows = json.loads(data)
    ids = [r['item_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate item_id in annotations')
    official = cfg.get('protocol') == OFFICIAL_PROTOCOL
    if official:
        rows = [r for r in rows if r['task_type'] == 'TQA']
    if mode == 'smoke':
        groups = defaultdict(list)
        for row in rows:
            groups[(row['task_type'], row['dataset_name'])].append(row)
        rng = random.Random(cfg['seed'])
        rows = [r for key in sorted(groups) for r in rng.sample(
            groups[key], min(per_group, len(groups[key])))]
    # Build image index once; detect ambiguity instead of guessing an image.
    index = defaultdict(list)
    for p in (root / 'images').rglob('*'):
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
            index[p.stem].append(p)
    hashes = {}
    prepared = []
    for r in rows:
        iid = str(r['image_id'])
        # IDs such as TabFact_*.html.csv are opaque identifiers. Only strip
        # actual image suffixes, never .csv/.html components of an ID.
        image_name = Path(iid).name
        key = Path(image_name).stem if Path(image_name).suffix.lower() in {
            '.jpg', '.jpeg', '.png', '.webp', '.bmp'} else image_name
        matches = index.get(key, [])
        if len(matches) != 1:
            raise ValueError(f'Image {iid}: expected exactly one file, found {len(matches)}')
        p = matches[0]
        if p not in hashes:
            hashes[p] = digest(p.read_bytes())
        question = official_question(r) if official else r['input']
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Missing question: ' + r['item_id'])
        if official and '<image>' in question:
            raise ValueError('original_query already contains an image marker: ' + r['item_id'])
        prepared.append({'id': r['item_id'], 'image_id': iid,
                         'image': str(p), 'image_sha256': hashes[p],
                         'question': question, 'task_type': r['task_type'],
                         'dataset_name': r['dataset_name']})
        if official:
            prepared[-1].update(official_task='Table_VQA', question_source='original_query')
            if r['dataset_name'] == 'TabMCQ' or r.get('original_query_type') == 'TABMWP_multi_choice':
                prepared[-1]['question_source'] = 'original_query + original input options'
    return prepared, digest(data)
