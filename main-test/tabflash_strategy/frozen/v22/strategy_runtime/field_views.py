"""Bounded top-level projection of canonical JSON objects, without loading values."""
from __future__ import annotations

import json
import re

from .object_pages import canonical_chunks, SPECIAL
from .storage import canonical

VALUE_SPECIAL = re.compile(r'[{}\[\],"]')


def field_view(path, key, fields, *, max_chars=16000, chunk_bytes=65536, offset=0):
    if type(offset) is not int or offset < 0:
        raise ValueError('Invalid field page offset')
    if not isinstance(fields, (list, tuple)) or any(not isinstance(f, str) for f in fields):
        raise ValueError('Fields must be a list of top-level field names')
    if type(max_chars) is not int or not 1 <= max_chars <= 16000:
        raise ValueError('Invalid field view budget')
    names = {canonical(f).decode('utf-8'): f for f in fields}
    key_limit = max(256, max(map(len, names), default=0))
    available, omitted = [], 0
    found = set()
    preview = []
    total = 0
    mode, depth, in_string, escaped = 'start', 0, False, False
    key_text, selected, count = '', False, 0

    def emit(text):
        nonlocal total
        start = max(0, offset-total)
        end = min(len(text), offset+max_chars-total)
        if start < end:
            preview.append(text[start:end])
        total += len(text)

    def token(text):
        nonlocal key_text
        if mode == 'key':
            if key_text is not None:
                key_text = key_text + text if len(key_text) + len(text) <= key_limit else None
        elif selected:
            emit(text)

    for chunk in canonical_chunks(path, key, chunk_bytes=chunk_bytes):
        pos = 0
        while pos < len(chunk):
            if in_string:
                if escaped:
                    token(chunk[pos]); pos += 1; escaped = False; continue
                match = SPECIAL.search(chunk, pos)
                if match is None:
                    token(chunk[pos:]); break
                token(chunk[pos:match.start() + 1]); pos = match.start() + 1
                if match.group() == '\\':
                    escaped = True
                else:
                    in_string = False
                    if mode == 'key':
                        mode = 'colon'
                continue
            char = chunk[pos]
            if mode == 'start':
                if char != '{':
                    raise ValueError('Field selection requires an object')
                emit('{'); mode = 'key_or_end'; pos += 1
            elif mode == 'key_or_end':
                if char == '}':
                    emit('}'); mode = 'done'; pos += 1
                elif char == '"':
                    key_text = ''
                    mode = 'key'; token('"'); in_string = True; pos += 1
                else:
                    raise ValueError('Invalid canonical object key')
            elif mode == 'colon':
                if char != ':':
                    raise ValueError('Invalid canonical key separator')
                selected = key_text in names
                if key_text is not None and len(available) < 64:
                    available.append(json.loads(key_text))
                else:
                    omitted += 1
                if selected:
                    found.add(names[key_text])
                    emit((',' if count else '') + key_text + ':'); count += 1
                mode = 'value'; depth = 0; pos += 1
            elif mode == 'value':
                match = VALUE_SPECIAL.search(chunk, pos)
                if match is None:
                    token(chunk[pos:]); break
                token(chunk[pos:match.start()]); char = match.group(); pos = match.start() + 1
                if char == '"':
                    token(char); in_string = True
                elif char in '[{':
                    token(char); depth += 1
                elif char in ']}' and depth:
                    token(char); depth -= 1
                elif depth == 0 and char in ',}':
                    selected = False
                    if char == ',':
                        mode = 'key_or_end'
                    else:
                        emit('}'); mode = 'done'
                else:
                    token(char)
            else:
                raise ValueError('Data follows canonical object')
    if mode != 'done' or in_string or escaped:
        raise ValueError('Incomplete canonical object')
    text = ''.join(preview)
    truncated = total > offset+max_chars
    partial = offset > 0 or truncated
    return {'data': None if partial else json.loads(text), 'preview': text if partial else None,
            'truncated': truncated, 'total_chars': total,
            'offset':offset,'next_offset':offset+len(text) if truncated else None,
            'missing_fields': [field for field in fields if field not in found],
            'available_fields': available, 'omitted_field_names': omitted}
