"""Deterministic batch-bound candidate reuse. No gold or sample labels are read."""
from copy import deepcopy
import json

from . import transport
from .strategy_controller import memory_errors
from .strategy_guards import memory_risks


def digest(value):
    return transport.digest(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def compact(entry):
    # Evidence refs belong to the originating sample, never the next sample.
    keys = ('kind', 'role', 'roles', 'condition', 'do', 'avoid', 'limits')
    value = {k: deepcopy(entry[k]) for k in keys if k in entry}
    value['id'] = digest(value)[:20]
    value['status'] = 'experimental_candidate_not_validated'
    return value


def merge_candidates(previous, memories, stable_no_change=False):
    accepted, rejected = [], []
    entries = {}
    for e in previous:
        risks = memory_risks(e)
        if risks:
            rejected.append({'id': e['id'], 'reason': 'quality_quarantine', 'risks': risks})
        else:
            entries[e['id']] = e
    for sample_id, memory in memories:
        if memory.get('status') != 'candidate':
            rejected.append({'sample': sample_id, 'reason': memory.get('status', 'missing')})
            continue
        for entry in memory.get('updates', []):
            if memory_errors({'updates': [entry]}):
                rejected.append({'sample': sample_id, 'reason': 'invalid_candidate'})
                continue
            risks = memory_risks(entry)
            if risks:
                rejected.append({'sample': sample_id, 'reason': 'quality_quarantine', 'risks': risks,
                                 'entry': entry})
                continue
            value = compact(entry)
            entries[value['id']] = value
            accepted.append({'id': value['id'], 'source_sample': sample_id,
                             'evidence_refs': entry['evidence_refs'], 'status': 'candidate_only'})
    if stable_no_change and list(entries.values()) == previous:
        return deepcopy(previous), {'accepted_candidates': accepted, 'rejected': rejected,
                                    'validation': 'none; checker is not ground truth',
                                    'selected_ids': [e['id'] for e in previous]}
    # Balanced role documents; recent entries first within each document.
    # This is bounded experimental reuse, never promotion based on checker passed.
    groups = {k: [] for k in ('routing', 'understand', 'select', 'solve', 'check')}
    for entry in reversed(list(entries.values())):
        groups[entry.get('role') if entry['kind'] == 'role' else 'routing'].append(entry)
    selected = []
    for i in range(max((len(g) for g in groups.values()), default=0)):
        for group in groups.values():
            if i < len(group):
                proposal = selected + [group[i]]
                if len(proposal) <= 32 and len(json.dumps(proposal, ensure_ascii=False).encode()) <= 24000:
                    selected = proposal
    return selected, {'accepted_candidates': accepted, 'rejected': rejected,
                      'validation': 'none; checker is not ground truth', 'selected_ids': [e['id'] for e in selected]}


class ControllerBatches:
    def __init__(self, root, cfg, rows):
        self.root, self.cfg = root, cfg
        self.size = cfg['strategy_controller']['batch_learning']['size']
        self.rows = rows
        self.durable = cfg['strategy_controller'].get('durable_memory', False)

    def snapshot(self, index, rows):
        path = self.root / 'controller_learning' / f'batch_{index:04d}.json'
        ids = [r['id'] for r in rows]
        if path.exists():
            value = transport.read_json(path)
            if value['sample_ids'] != ids:
                raise ValueError('Batch membership changed')
            if digest(value['memory']) != value['memory_sha256']:
                raise ValueError('Frozen experience selection checksum mismatch')
            if self.durable:
                from .durable_memory import load
                load(self.root, value['library_sha256'])
            return value
        if self.durable:
            from .durable_memory import load, store, recall
            if index:
                prior = transport.read_json(self.root / 'controller_learning' / f'batch_{index-1:04d}_commit.json')
                library = load(self.root, prior['library_sha256'])
            else:
                if self.cfg['strategy_controller'].get('memory'):
                    raise ValueError('New durable-memory experiment starts empty; do not silently import old case summaries')
                library = []
            memory = recall(library, '\n'.join(r['question'] for r in rows))
            value = {'index': index, 'sample_ids': ids, 'memory': memory,
                     'memory_sha256': digest(memory), 'library_sha256': store(self.root, library)}
            transport.save_json(path, value)
            return value
        if index:
            prior = self.root / 'controller_learning' / f'batch_{index-1:04d}_commit.json'
            if not prior.exists():
                raise ValueError('Previous batch has not committed')
            memory = transport.read_json(prior)['memory']
        else:
            memory = [compact(e) for e in self.cfg['strategy_controller'].get('memory', [])]
        value = {'index': index, 'sample_ids': ids, 'memory': memory, 'memory_sha256': digest(memory)}
        transport.save_json(path, value)
        return value

    def bind(self, cfg, snapshot):
        bound = deepcopy(cfg)
        bound['strategy_controller'].update(memory=deepcopy(snapshot['memory']),
            memory_sha256=snapshot['memory_sha256'], batch_index=snapshot['index'])
        if self.durable:
            bound['strategy_controller']['library_sha256'] = snapshot['library_sha256']
        return bound

    def commit(self, snapshot):
        path = self.root / 'controller_learning' / f"batch_{snapshot['index']:04d}_commit.json"
        if path.exists():
            value = transport.read_json(path)
            if self.durable:
                from .durable_memory import load
                load(self.root, value['library_sha256'])
            return value
        memories = []
        for sid in snapshot['sample_ids']:
            folder = self.root / 'samples' / sid
            result_path = folder / 'result.json'
            if not result_path.exists():
                return None  # Incomplete execution must not advance the learning boundary.
            result = transport.read_json(result_path)
            if result.get('strategy_maintenance_pending'):
                return None
            memories.append((sid, result.get('strategy_memory', {'status': 'failed'})))
        if self.cfg['strategy_controller'].get('trajectory_memory'):
            from .trajectory_memory import archive
            archive(self.root, snapshot['index'], [r for r in self.rows if r['id'] in snapshot['sample_ids']])
        if self.durable:
            from .durable_memory import load, store, merge, recall
            library, audit = merge(load(self.root, snapshot['library_sha256']), memories)
            identity = store(self.root, library)
            memory = recall(library, '\n'.join(r['question'] for r in self.rows if r['id'] in snapshot['sample_ids']))
            value = {'memory': memory, 'memory_sha256': digest(memory), 'audit': audit,
                     'base_memory_sha256': snapshot['memory_sha256'],
                     'base_library_sha256': snapshot['library_sha256'], 'library_sha256': identity,
                     'library_entries': len(library)}
            transport.save_json(path, value)
            transport.save_json(self.root / 'controller_learning' / 'latest_library.json', library)
            for owner in ('routing', 'understand', 'select', 'solve', 'check'):
                transport.save_json(self.root / 'controller_learning' / 'role_libraries' / (owner + '.json'),
                    [e for e in library if (e.get('role') if e['kind'] == 'role' else 'routing') == owner])
            transport.save_json(self.root / 'controller_learning' / 'latest_memory.json', memory)
            return value
        memory, audit = merge_candidates(snapshot['memory'], memories,
            stable_no_change=self.cfg['strategy_controller'].get('simple_workflow', False))
        value = {'memory': memory, 'memory_sha256': digest(memory), 'audit': audit,
                 'base_memory_sha256': snapshot['memory_sha256']}
        transport.save_json(path, value)
        transport.save_json(self.root / 'controller_learning' / 'latest_memory.json', memory)
        return value
