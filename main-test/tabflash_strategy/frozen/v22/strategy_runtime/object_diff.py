"""Bounded-memory version comparison; large changes use exact replacement intervals."""
from __future__ import annotations

import difflib
from pathlib import Path
import re
import tempfile

from .object_pages import display_chunks

SMALL_CHARS = 16000
BLOCK_CHARS = 16384


def spool(objects, ref, output):
    key = ref['sha256']
    if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{64}', key):
        raise ValueError('Invalid object reference')
    total = 0
    path = objects.root / key[:2] / (key + '.json')
    with path.open('rb') as source:
        first = source.read(1)
    source_type = {b'"': 'string', b'{': 'object', b'[': 'array', b't': 'boolean',
                   b'f': 'boolean', b'n': 'null'}.get(first, 'number')
    for text in display_chunks(path, key):
        output.write(text.encode('utf-32-le'))
        total += len(text)
    output.flush()
    return total, source_type


def segment(file, start, count):
    file.seek(start * 4)
    return file.read(count * 4).decode('utf-32-le')


def affixes(left, right, left_length, right_length):
    limit = min(left_length, right_length)
    prefix = 0
    while prefix < limit:
        count = min(BLOCK_CHARS, limit - prefix)
        a, b = segment(left, prefix, count), segment(right, prefix, count)
        if a != b:
            prefix += next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            break
        prefix += count
    suffix = 0
    while suffix < limit - prefix:
        count = min(BLOCK_CHARS, limit - prefix - suffix)
        a = segment(left, left_length - suffix - count, count)
        b = segment(right, right_length - suffix - count, count)
        if a != b:
            suffix += next(i for i, (x, y) in enumerate(zip(reversed(a), reversed(b))) if x != y)
            break
        suffix += count
    return prefix, suffix


def compare_objects(objects, left, right, *, max_chars=8000):
    if type(max_chars) is not int or not 1 <= max_chars <= 16000:
        raise ValueError('Invalid diff budget')
    work = Path(objects.root).parent / 'diff_work'
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=work) as a, tempfile.TemporaryFile(dir=work) as b:
        na, ta = spool(objects, left, a)
        nb, tb = spool(objects, right, b)
        prefix, suffix = affixes(a, b, na, nb)
        ranges = {'left_change': {'start': prefix, 'end': na - suffix},
                  'right_change': {'start': prefix, 'end': nb - suffix},
                  'left_chars': na, 'right_chars': nb, 'left_type': ta, 'right_type': tb,
                  'type_changed': ta != tb}
        type_header = f'Source type changed: {ta} -> {tb}\n' if ta != tb else ''
        if na <= SMALL_CHARS and nb <= SMALL_CHARS:
            aa, bb = segment(a, 0, na), segment(b, 0, nb)
            lines = difflib.unified_diff(aa.splitlines(keepends=True), bb.splitlines(keepends=True),
                                        fromfile=left['sha256'], tofile=right['sha256'])
            text = type_header + ''.join(line if line.endswith('\n') else line + '\n\\ No newline at end of file\n'
                           for line in lines)
            return dict(text=text[:max_chars], total_chars=len(text), truncated=len(text) > max_chars,
                        mode='unified', left=left, right=right, **ranges)
        if prefix == na == nb and ta == tb:
            return dict(text='', total_chars=0, truncated=False, mode='replacement_interval',
                        left=left, right=right, **ranges)
        # An exact contiguous replacement, not a claim of minimal line-edit hunks.
        left_count, right_count = na - suffix - prefix, nb - suffix - prefix
        header = type_header + f'Character replacement: left [{prefix},{na-suffix}) -> right [{prefix},{nb-suffix})\n'
        labels = ('LEFT:\n', '\nRIGHT:\n')
        available = max(0, max_chars - len(header) - sum(map(len, labels)))
        left_budget = min(left_count, available // 2)
        right_budget = min(right_count, available - left_budget)
        left_budget = min(left_count, available - right_budget)
        text = header + labels[0] + segment(a, prefix, left_budget) + labels[1] + segment(b, prefix, right_budget)
        full_length = len(header) + sum(map(len, labels)) + left_count + right_count
        return dict(text=text[:max_chars], total_chars=full_length, truncated=full_length > max_chars,
                    mode='replacement_interval', left_omitted_chars=left_count-left_budget,
                    right_omitted_chars=right_count-right_budget, left=left, right=right, **ranges)
