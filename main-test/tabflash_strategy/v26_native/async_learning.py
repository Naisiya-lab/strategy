"""Continuous local GPU dispatch. Only the publisher writes the global library."""
import gzip
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

from tool_loop_runtime import durable_memory as dm, trajectory_memory, transport
from tool_loop_runtime.controller_batches import digest


class Stream:
    def __init__(self, root, rows, size):
        self.root, self.size = root, size
        self.rows = {r['id']: r for r in rows}
        self.folder = root / 'controller_learning' / 'stream'
        self.folder.mkdir(parents=True, exist_ok=True)
        self.latest = self.folder / 'published.json.gz'
        self.journal = self.folder / 'completion_order.json'
        self.order = transport.read_json(self.journal) if self.journal.exists() else []
        self.seen = set(self.order)
        if len(self.order) != len(self.seen) or self.seen - self.rows.keys():
            raise ValueError('Invalid completion order')
        if self.latest.exists():
            with gzip.open(self.latest, 'rt', encoding='utf8') as f:
                version, sha, library = json.load(f)
            if dm.digest(library) != sha or version * size > len(self.order):
                raise ValueError('Invalid published strategy checkpoint')
        else:
            version, sha, library = 0, dm.digest([]), []
        self.head = (version, sha, library)
        self.lock = threading.Lock()
        self.sent = version
        self.futures = []
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='strategy-publish')
        # A process may stop after saving a terminal result and before its callback.
        missing = []
        for sid in self.rows.keys() - self.seen:
            p = root/'samples'/sid/'result.json'
            if p.exists() and not transport.read_json(p).get('strategy_maintenance_pending'):
                missing.append((p.stat().st_mtime_ns, sid))
        if missing:
            self.order.extend(sid for _,sid in sorted(missing))
            self.seen.update(self.order)
            transport.save_json(self.journal, self.order)

    def bind(self, row, folder, cfg):
        p = folder/'strategy_binding.json'
        if p.exists():
            binding = transport.read_json(p)
            if digest(binding['memory']) != binding['memory_sha256']:
                raise ValueError('Invalid saved strategy binding')
        else:
            with self.lock:
                version, sha, library = self.head
            memory = dm.recall(library, row['question'])
            binding = dict(memory=memory, memory_sha256=digest(memory),
                           batch_index=version, library_sha256=sha)
        bound = deepcopy(cfg)
        bound['strategy_controller'].update(binding)
        return bound

    def received(self, sid):
        if sid not in self.seen:
            self.order.append(sid)
            transport.save_json(self.journal, self.order)
            self.seen.add(sid)
        self.schedule()

    def schedule(self):
        while (self.sent + 1) * self.size <= len(self.order):
            i = self.sent
            ids = self.order[i*self.size:(i+1)*self.size]
            self.futures.append(self.pool.submit(self.publish, i, ids))
            self.sent += 1

    def publish(self, index, ids):
        version, base, library = self.head
        if index != version:
            raise RuntimeError('Prior strategy update has not published')
        memories = []
        for sid in ids:
            r = transport.read_json(self.root/'samples'/sid/'result.json')
            memories.append((sid, r.get('strategy_memory') or {'status':'failed'}))
        updated, audit = dm.merge(library, memories)  # creates new entries, never mutates head
        identity = dm.digest(updated)
        trajectory_memory.archive(self.root, index, [self.rows[s] for s in ids])
        transport.save_json(self.folder / f'update_{index+1:04d}.json',
                            dict(sample_ids=ids, base=base, published=identity, audit=audit))
        tmp = self.latest.with_suffix('.tmp')
        with gzip.open(tmp, 'wt', encoding='utf8', compresslevel=3) as f:
            json.dump([version+1, identity, updated], f, ensure_ascii=False, separators=(',',':'))
        os.replace(tmp, self.latest)
        with self.lock:
            self.head = (version+1, identity, updated)
        print(f'Strategy version {version+1} published after {self.size} completions', flush=True)

    def close(self):
        self.pool.shutdown(wait=True)
        for future in self.futures:
            future.result()


@contextmanager
def installed(runner, size):
    stream = None
    sample, jobs, needs = runner.run_sample, runner.run_jobs, runner.recovery.needs_run

    def initialize(root, rows):
        nonlocal stream
        stream = Stream(root, rows, size)

    def dispatch(row, folder, cfg, *args):
        return sample(row, folder, stream.bind(row, folder, cfg), *args)

    def pending(folder, **kwargs):
        return folder.name not in stream.seen and needs(folder, **kwargs)

    def continuous(items, work, done, *args, **kwargs):
        stream.schedule()
        def complete(outcome):
            row, result, error, failure = outcome
            done(outcome)
            if result is not None and not result.get('strategy_maintenance_pending'):
                stream.received(row['id'])
        try:
            return jobs(items, work, complete, *args, **kwargs)
        finally:
            stream.close()  # drain publications while runner still owns the run lock

    try:
        with patch.object(runner, 'run_sample', dispatch), patch.object(runner, 'run_jobs', continuous), \
             patch.object(runner.recovery, 'needs_run', pending):
            yield initialize
    finally:
        if stream is not None:
            stream.pool.shutdown(wait=True)
