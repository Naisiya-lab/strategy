"""Keep online candidates out of execution until the existing publisher validates them."""
from .storage import read, immutable_json, digest
from copy import deepcopy


def record_pending(library, candidate_snapshot, event_id):
    if not candidate_snapshot:
        return None
    candidate = library.bundle(candidate_snapshot)
    record = {'event_id': event_id, 'candidate_snapshot': candidate_snapshot,
              'versions': candidate['snapshot']['versions'], 'status': 'awaiting_validation',
              'reason': 'Evidence references prove provenance, not an effective procedure.'}
    immutable_json(library.root / 'pending' / (event_id + '.json'), record)
    from .candidate_validation import enqueue_candidate
    enqueue_candidate(library,candidate_snapshot,event_id)
    return record


def validated_snapshot(library, domain=None, cfg=None):
    """Publisher is the sole writer of current.json; recheck its immutable release record."""
    path = library.root / 'current.json'
    if not path.exists():
        return None
    pointer = read(path)
    release = read(library.root / 'releases' / (pointer['operation_id'] + '.json'))
    if release['snapshot_id'] != pointer['snapshot_id']:
        raise ValueError('Release pointer disagrees with release evidence')
    bundle = library.bundle(pointer['snapshot_id'])
    if bundle['snapshot']['purpose'] != 'production' or not bundle['snapshot'].get('validation_report'):
        raise ValueError('Online adoption requires a validated production release')
    if cfg is not None:
        from .compatibility import current_binding
        live=deepcopy(cfg)
        live['strategy']=dict(live.get('strategy',{}),max_items=3,max_utf8_bytes=4096)
        if bundle['snapshot'].get('execution_binding') != current_binding(live):
            raise ValueError('Validated strategy execution configuration changed')
    versions = [v for v,e in bundle['entries'].items()
                if domain is None or domain in e.get('scopes', []) or 'shared' in e.get('scopes', [])]
    value = dict(bundle['snapshot'], purpose='online', versions=sorted(versions), domain=domain,
                 validated_release=pointer['snapshot_id'])
    sid = digest(value)
    immutable_json(library.root / 'snapshots' / (sid + '.json'), value)
    return sid


def excluded_versions(library):
    """Explicit reviewed dispositions, never a text blacklist."""
    return {read(path)['version'] for path in (library.root / 'dispositions').glob('*.json')
            if read(path).get('status') in ('retired', 'non_executable')}


def execution_snapshot(library, snapshot):
    """Legacy online proposals remain readable, but cannot seed new execution."""
    if not snapshot:
        return None
    bundle = library.bundle(snapshot)
    trusted = bool(bundle['snapshot'].get('validated_release'))
    blocked = excluded_versions(library)
    versions = [v for v,e in bundle['entries'].items() if v not in blocked and
                (trusted or e['origin'] == 'human_engineering')]
    if not versions:
        return None
    value = dict(bundle['snapshot'], purpose='online', versions=sorted(versions))
    sid = digest(value)
    immutable_json(library.root / 'snapshots' / (sid + '.json'), value)
    return sid
