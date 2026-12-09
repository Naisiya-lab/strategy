"""Bounded-memory pages of the canonical UTF-8 JSON files written by Objects.

Every page scans and hashes the complete file before returning. This bounds memory,
not I/O time. String objects are unescaped; all other objects retain canonical JSON.
"""
from __future__ import annotations

import codecs
import hashlib
import json
import os
import re

SPECIAL = re.compile(r'[\\"]')
ESCAPES = {'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f',
           'n': '\n', 'r': '\r', 't': '\t'}


class StringChunks:
    def __init__(self):
        self.pending = ''
        self.closed = False

    def decode(self, text):
        text = self.pending + text
        self.pending = ''
        output = []
        index = 0
        while index < len(text):
            if self.closed:
                raise ValueError('Data follows canonical JSON string')
            match = SPECIAL.search(text, index)
            if match is None:
                output.append(text[index:]); break
            output.append(text[index:match.start()])
            index = match.start()
            if text[index] == '"':
                self.closed = True; index += 1; continue
            if index + 1 == len(text):
                self.pending = text[index:]; break
            escape = text[index + 1]
            if escape == 'u':
                if index + 6 > len(text):
                    self.pending = text[index:]; break
                # Canonical ensure_ascii=False uses these escapes for control codes.
                output.append(json.loads('"' + text[index:index + 6] + '"'))
                index += 6
            else:
                if escape not in ESCAPES:
                    raise ValueError('Invalid canonical string escape')
                output.append(ESCAPES[escape]); index += 2
        return ''.join(output)


def canonical_chunks(path, key, *, chunk_bytes=65536):
    """Internal iterator: callers MUST exhaust it before returning any evidence."""
    if type(chunk_bytes) is not int or not 1 <= chunk_bytes <= 65536:
        raise ValueError('Invalid streaming chunk size')
    checksum = hashlib.sha256()
    decoder = codecs.getincrementaldecoder('utf-8')()
    from .storage import native_path
    with open(native_path(path), 'rb') as file:
        before = os.fstat(file.fileno())
        length = before.st_size
        if not length:
            raise ValueError('Empty evidence object')
        file.seek(-1, os.SEEK_END)
        if file.read(1) == b'\n':
            length -= 1  # Objects writes exactly one non-content trailing newline.
        file.seek(0)
        remaining = length
        while remaining:
            block = file.read(min(chunk_bytes, remaining))
            if not block:
                raise ValueError('Evidence object changed during page read')
            remaining -= len(block)
            checksum.update(block)
            yield decoder.decode(block, final=not remaining)
        after = os.fstat(file.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Evidence object changed during page read')
    if checksum.hexdigest() != key:
        raise ValueError('Evidence object hash mismatch')


def verify_object(path, key):
    for _ in canonical_chunks(path, key):
        pass


def display_chunks(path, key, *, chunk_bytes=65536, raw_json=False):
    """Internal iterator; exhaust to validate the full source before using output."""
    string = None
    first = True
    for text in canonical_chunks(path, key, chunk_bytes=chunk_bytes):
        if first and text:
            first = False
            if not raw_json and text.startswith('"'):
                string = StringChunks(); text = text[1:]
        if string is not None:
            text = string.decode(text)
        yield text
    if string is not None and (not string.closed or string.pending):
        raise ValueError('Incomplete canonical JSON string')


def text_page(path, key, *, offset, max_chars, chunk_bytes=65536, raw_json=False):
    if type(offset) is not int or offset < 0 or type(max_chars) is not int or not 1 <= max_chars <= 16000:
        raise ValueError('Invalid artifact page')
    parts, total = [], 0
    for text in display_chunks(path, key, chunk_bytes=chunk_bytes, raw_json=raw_json):
        start = max(0, offset - total)
        end = min(len(text), offset + max_chars - total)
        if start < end:
            parts.append(text[start:end])
        total += len(text)
    end = min(offset + max_chars, total)
    return {'text': ''.join(parts), 'total_chars': total, 'offset': offset,
            'has_more': end < total, 'next_offset': end if end < total else None, 'sha256': key}
