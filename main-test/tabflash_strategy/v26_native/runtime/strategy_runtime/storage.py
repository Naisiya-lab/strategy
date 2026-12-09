"""Small immutable stores. Each run/sample has one writer; readers verify hashes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile



def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def safe_id(value):
    value = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value):
        raise ValueError("Invalid identifier: " + value)
    return value


def read(path):
    return json.loads(Path(native_path(path)).read_text(encoding="utf-8"))


def native_path(path):
    """Windows rename/replace may reject long paths even when open() accepts them."""
    value = os.path.abspath(os.fspath(path))
    if os.name != 'nt' or value.startswith('\\\\?\\'):
        return value
    if value.startswith('\\\\'):
        return '\\\\?\\UNC\\' + value[2:]
    return '\\\\?\\' + value


def atomic_json(path, value):
    path = Path(native_path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(canonical(value) + b"\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(native_path(tmp), native_path(path))
    finally:
        Path(tmp).unlink(missing_ok=True)


def immutable_json(path, value):
    path = Path(native_path(path))
    if path.exists():
        if read(path) != value:
            raise ValueError("Immutable record changed: " + str(path))
        return
    # Publish a completely written file without overwriting an existing version.
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".immutable-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(canonical(value) + b"\n")
            out.flush()
            os.fsync(out.fileno())
        try:
            if os.name == 'nt':
                # Windows rename fails if destination exists; no hardlink privilege needed.
                os.rename(native_path(tmp), native_path(path))
            else:
                os.link(tmp, path)
        except FileExistsError:
            if read(path) != value:
                raise ValueError("Immutable record conflict: " + str(path))
    finally:
        Path(tmp).unlink(missing_ok=True)


class Objects:
    def __init__(self, root):
        self.root = Path(root)

    def put(self, value):
        key = digest(value)
        immutable_json(self.root / key[:2] / (key + ".json"), value)
        return {"sha256": key, "bytes": len(canonical(value))}

    def get(self, ref):
        key = ref["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("Invalid object reference")
        value = read(self.root / key[:2] / (key + ".json"))
        if digest(value) != key:
            raise ValueError("Evidence object hash mismatch")
        return value

    def page(self, ref, *, offset=0, max_chars=4000, raw_json=False):
        from .object_pages import text_page
        key = ref['sha256']
        if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{64}', key):
            raise ValueError('Invalid object reference')
        return text_page(self.root / key[:2] / (key + '.json'), key, offset=offset,
                         max_chars=max_chars, raw_json=raw_json)

    def verify(self, ref):
        from .object_pages import verify_object
        key = ref['sha256']
        if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{64}', key):
            raise ValueError('Invalid object reference')
        verify_object(self.root / key[:2] / (key + '.json'), key)

    def fields(self, ref, fields, *, max_chars=16000, offset=0):
        from .field_views import field_view
        key = ref['sha256']
        if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{64}', key):
            raise ValueError('Invalid object reference')
        return field_view(self.root / key[:2] / (key + '.json'), key, fields, max_chars=max_chars,offset=offset)
