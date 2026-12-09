"""Bounded evidence views; missing legacy request bodies are never fabricated."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

from .storage import read, safe_id
from .trace_store import TraceStore


class TraceReader:
    def __init__(self, sample_dir):
        self.sample = Path(sample_dir)
        self.store = TraceStore(sample_dir)

    def list_events(self, *, role=None, kind=None, offset=0, limit=20):
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Invalid page: limit must be 1..100")
        path = self._sync_index()
        clauses, parameters = [], []
        for name, value in (('role', role), ('kind', kind)):
            if value is not None:
                clauses.append(name + ' = ?'); parameters.append(value)
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('BEGIN')
            total = db.execute('SELECT COUNT(*) FROM event_catalog' + where, parameters).fetchone()[0]
            ids = db.execute('SELECT id FROM event_catalog' + where + ' ORDER BY time,id LIMIT ? OFFSET ?',
                             parameters + [limit, offset]).fetchall()
            # Return authoritative files, never the cached event body.
            events = [read(self.store.root / 'events' / (safe_id(eid) + '.json')) for (eid,) in ids]
        return {"items": events, "total": total,
                "has_more": offset+limit < total, "next_offset": offset+limit if offset+limit < total else None}

    def event(self, event_id, fields=None, *, max_chars=16000, offset=0):
        if not 1 <= max_chars <= 16000:
            raise ValueError('Invalid event budget')
        event = read(self.store.root / "events" / (safe_id(event_id) + ".json"))
        if fields is None or fields == ['*'] or fields == '*':
            page = self.store.objects.page(event['payload'], offset=offset, max_chars=max_chars, raw_json=True)
            partial = offset > 0 or page['has_more']
            return {'event': event, 'data': None if partial else json.loads(page['text']),
                    'preview': page['text'] if partial else None,
                    'truncated': page['has_more'], 'total_chars': page['total_chars'],
                    'offset': offset, 'next_offset': offset+len(page['text']) if page['has_more'] else None,
                    'missing_fields': [], 'data_ref': event['payload']}
        if isinstance(fields, str):
            fields = [fields]
        view = self.store.objects.fields(event['payload'], fields, max_chars=max_chars, offset=offset)
        if view['missing_fields']:
            view['read_hint'] = 'Use available_fields, or omit fields and read the complete event with offset pagination.'
        return dict(view, event=event, data_ref=event['payload'])

    def learning_event(self, event_id, *, max_chars=3000, offset=0):
        from .learning_views import event_fields
        event = read(self.store.root/'events'/(safe_id(event_id)+'.json'))
        fields = event_fields(event['kind'])
        if fields is None:
            return self.event(event_id,max_chars=max_chars,offset=offset)
        # Stream the projected page; do not load a whole long trajectory to filter it.
        view = self.store.objects.fields(event['payload'],fields,max_chars=max_chars,offset=offset)
        view.update(event=event,missing_fields=[],data_ref=event['payload'],
                    view_scope='output_first; request input available via fields=[input] or request_ref' if event['kind']=='model_attempt' else 'task_evidence; operational envelope omitted')
        if event['kind']=='tool_execution':
            tool=self.store.objects.fields(event['payload'],['tool'],max_chars=512).get('data') or {}
            if tool.get('tool')=='extract_subtables':
                view['schema_note'] = ('Extraction range expands to preserve whole merged cells; HTML retains recognized spans. '
                    'Legacy expanded_for_merges means range expansion, not splitting merged cells. '
                    'This is a reader-side schema explanation, not a historical model observation.')
        if event['kind']=='final_answer':
            view['view_scope']='effective_host_decision_not_independent_correctness; raw checker model_attempt may differ'
            view['read_hint']='Read fields=[answer] for the answer or fields=[answer_validation] for full checks. These are omitted here, not absent.'
        return view

    def ancestry(self, event_id, *, max_events=100):
        """Walk recorded parents; report dangling links and bounded frontier explicitly."""
        if not 1 <= max_events <= 100:
            raise ValueError('Invalid ancestry budget')
        pending, seen, events, missing = [safe_id(event_id)], set(), [], []
        while pending and len(seen) < max_events:
            eid = pending.pop(0)
            if eid in seen:
                continue
            seen.add(eid)
            path = self.store.root/'events'/(safe_id(eid)+'.json')
            if not path.is_file():
                missing.append(eid)
                continue
            event = read(path)
            self.store.objects.verify(event['payload'])
            events.append(event)
            pending.extend(parent for parent in event['parents'] if parent not in seen and parent not in pending)
        return {'events': events, 'missing_event_ids': missing, 'frontier': pending,
                'truncated': bool(pending)}

    def artifact(self, ref, *, offset=0, max_chars=4000):
        return self.store.objects.page(ref, offset=offset, max_chars=max_chars)

    def compare(self, left, right, *, max_chars=8000):
        from .object_diff import compare_objects
        return compare_objects(self.store.objects, left, right, max_chars=max_chars)

    def _sync_index(self, *, verify_all=False):
        """Stream directory metadata; parse only new/changed immutable event files.

        SQLite is a derived navigation cache. File size/mtime/ctime detect ordinary
        changes; explicit rebuild additionally verifies every referenced payload.
        This is not a tamper-proof authenticity check of the source directory.
        """
        self.store.root.mkdir(parents=True, exist_ok=True)
        path = self.store.root / 'index.sqlite'
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS event_catalog ('
                       'id TEXT PRIMARY KEY, role TEXT, kind TEXT, stage TEXT, time TEXT, '
                       'size INTEGER, mtime INTEGER, ctime INTEGER)')
            for name, columns in (('time', 'time,id'), ('role', 'role,time,id'),
                                  ('kind', 'kind,time,id'), ('role_kind', 'role,kind,time,id')):
                db.execute('CREATE INDEX IF NOT EXISTS event_catalog_' + name + ' ON event_catalog (' + columns + ')')
            db.execute('CREATE TEMP TABLE seen (id TEXT PRIMARY KEY)')
            folder = self.store.root / 'events'
            if folder.exists():
                with os.scandir(folder) as entries:
                    for entry in entries:
                        if not entry.name.endswith('.json') or not entry.is_file():
                            continue
                        eid = safe_id(Path(entry.name).stem)
                        stat = entry.stat()
                        stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                        cached = db.execute('SELECT size,mtime,ctime FROM event_catalog WHERE id=?', (eid,)).fetchone()
                        db.execute('INSERT INTO seen VALUES (?)', (eid,))
                        if verify_all or cached != stamp:
                            event = read(entry.path)
                            if event['event_id'] != eid:
                                raise ValueError('Event filename and identity differ: ' + eid)
                            if verify_all:
                                self.store.objects.verify(event['payload'])
                            db.execute('INSERT OR REPLACE INTO event_catalog VALUES (?,?,?,?,?,?,?,?)',
                                       (eid, event['role'], event['kind'], event['stage'], event['recorded_at'], *stamp))
            db.execute('DELETE FROM event_catalog WHERE id NOT IN (SELECT id FROM seen)')
        return str(path)

    def rebuild_index(self):
        return self._sync_index(verify_all=True)

    def import_legacy(self):
        imported = 0
        paths = list((self.sample/'attempts').glob('*.json')) + list(self.sample.glob('r*.json'))
        for path in sorted(paths):
            value = read(path)
            data = {"legacy_path": path.relative_to(self.sample).as_posix(), "record": value,
                    "request_completeness": "unknown_legacy_request_not_recorded"}
            self.store.record('legacy', path.stem, value.get('role', 'unknown'), data,
                              logical_id=data['legacy_path'])
            imported += 1
        return {"imported": imported, "request_completeness": "unknown"}
