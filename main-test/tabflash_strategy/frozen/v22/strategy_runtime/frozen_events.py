"""Page a frozen event set without retaining every event body in memory."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .storage import safe_id


def frozen_event_page(sample_dir, event_files, *, offset=0, limit=8):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('Invalid frozen event page')
    root = Path(sample_dir) / 'evidence'
    work = root / 'page_work'
    work.mkdir(parents=True, exist_ok=True)
    # A disposable index cannot silently admit newer events, nor trust mutable
    # shared cache metadata. Every frozen file is verified, even off-page.
    with TemporaryDirectory(prefix='frozen-', dir=work) as temporary:
        with closing(sqlite3.connect(Path(temporary) / 'events.sqlite')) as db, db:
            db.execute('PRAGMA cache_size=-1024')
            db.execute('PRAGMA temp_store=FILE')
            db.execute('CREATE TABLE events (id TEXT PRIMARY KEY, time TEXT, kind TEXT, role TEXT, stage TEXT)')
            for eid, expected in event_files.items():
                raw = (root / 'events' / (safe_id(eid)+'.json')).read_bytes()
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError('Frozen event changed: '+eid)
                event = json.loads(raw)
                if event['event_id'] != eid:
                    raise ValueError('Frozen event filename and identity differ: '+eid)
                fields = (eid, event['recorded_at'], event['kind'], event['role'], event['stage'])
                if any(not isinstance(value, str) for value in fields):
                    raise ValueError('Frozen event metadata must be text: '+eid)
                db.execute('INSERT INTO events VALUES (?,?,?,?,?)', fields)
            db.execute('CREATE INDEX event_order ON events(time,id)')
            rows = db.execute('SELECT id,kind,role,stage FROM events ORDER BY time,id LIMIT ? OFFSET ?',
                              (limit, offset)).fetchall()
    total = len(event_files)
    return {'items': [dict(zip(('event_id', 'kind', 'role', 'stage'), row)) for row in rows],
            'total': total, 'has_more': offset+limit < total,
            'next_offset': offset+limit if offset+limit < total else None}
