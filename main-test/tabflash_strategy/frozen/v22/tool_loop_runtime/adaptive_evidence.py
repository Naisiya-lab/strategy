"""Immutable artifact values with explicit dependency invalidation and bounded views."""
from copy import deepcopy
import json
from . import transport


class Evidence:
    def __init__(self, folder):
        self.folder = folder
        self.path = folder / 'adaptive_evidence.json'
        self.state = transport.read_json(self.path) if self.path.exists() else {'artifacts': {}}

    def save(self):
        transport.save_json(self.path, self.state)

    def put(self, kind, value, parents=(), *, origin='program', metadata=None):
        for parent in parents:
            self.get(parent)
        if getattr(self, 'deduplicate_content', False):
            from .evidence_contract import signature
            key = signature(self, kind, value, parents)
            if key is not None:
                for ref, old in self.state['artifacts'].items():
                    if not old['valid'] or old['kind'] != kind: continue
                    try:
                        self.get(ref)
                        if signature(self, kind, old['value'], old['parents']) == key: return ref
                    except ValueError:
                        continue
        identity = {'kind': kind, 'value': value, 'parents': list(parents), 'metadata': metadata or {}}
        ref = 'e_' + transport.digest(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode())[:32]
        old = self.state['artifacts'].get(ref)
        if old and not old['valid']:
            # A rebuilt but textually identical table still has a new generation.
            identity['generation'] = len(self.state['artifacts'])
            ref = 'e_' + transport.digest(json.dumps(identity, sort_keys=True).encode())[:32]
        self.state['artifacts'].setdefault(ref, dict(identity, origin=origin, valid=True))
        self.save()
        return ref

    def get(self, ref):
        if not isinstance(ref, str):
            raise ValueError('Evidence reference must be a string')
        item = self.state['artifacts'].get(ref)
        if not item or not item['valid']:
            raise ValueError('Unknown or invalidated evidence reference: ' + str(ref))
        for parent in item['parents']:
            self.get(parent)
        return deepcopy(item)

    def resolve(self, ref):
        """Resolve exact IDs or unique kind/prefix aliases, never choose a candidate."""
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError('Evidence reference must be nonempty text')
        if ref in self.state['artifacts']:
            self.get(ref)  # Explicit stale identity must not silently bind a newer one.
            return ref
        candidates = [e['evidence_ref'] for e in self.directory()
                      if e['kind'] == ref or (ref.startswith('e_') and len(ref) >= 10 and e['evidence_ref'].startswith(ref))]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError('AMBIGUOUS_REFERENCE; choose an exact evidence_ref from: ' + ', '.join(candidates))
        raise ValueError('UNKNOWN_REFERENCE; choose a current evidence_ref from evidence_directory: ' + ref)

    def invalidate(self, refs, reason):
        invalid = set(refs)
        if any(ref not in self.state['artifacts'] for ref in invalid):
            raise ValueError('Cannot invalidate unknown evidence')
        while True:
            children = {ref for ref, item in self.state['artifacts'].items() if set(item['parents']) & invalid}
            if children <= invalid:
                break
            invalid.update(children)
        for ref in invalid:
            self.state['artifacts'][ref].update(valid=False, invalidation_reason=reason)
        self.save()
        return sorted(invalid)

    def latest(self, kind):
        return next((ref for ref, item in reversed(list(self.state['artifacts'].items())) if item['kind'] == kind and item['valid']), None)

    def directory(self):
        return [{'evidence_ref': ref, 'kind': item['kind'], 'origin': item['origin'], 'metadata': item['metadata']} for ref, item in self.state['artifacts'].items() if item['valid']]

    def page(self, ref, offset=0, max_chars=12000):
        if type(offset) is not int or offset < 0 or type(max_chars) is not int or not 1 <= max_chars <= 20000:
            raise ValueError('Invalid evidence page bounds')
        value = self.get(ref)
        text = json.dumps(value['value'], ensure_ascii=False)
        end = min(len(text), offset + max_chars)
        return {'evidence_ref': ref, 'text': text[offset:end], 'offset': offset, 'total_chars': len(text), 'has_more': end < len(text), 'next_offset': end if end < len(text) else None}
