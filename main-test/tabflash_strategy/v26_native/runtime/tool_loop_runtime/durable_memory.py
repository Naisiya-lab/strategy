"""Persistent role/routing experience bank with bounded, question-only recall.

Storage is not the prompt. No benchmark labels, references or accuracy scores
enter retrieval, revision or retention. Approval by a checker never validates a rule.
"""
from collections import Counter
from copy import deepcopy
import json
import re
from . import transport

FIELDS = ('kind', 'role', 'roles', 'scope', 'condition', 'cause', 'do', 'avoid', 'limits')
STOP = set('the a an and or of to in on for with from by as is are be this that it its '
           'table image question answer json format return output following provided '
           'please based using given should would can could'.split())


def digest(value):
    return transport.digest(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())


def tokens(text):
    return {w for w in re.findall(r'[a-z]{3,}', text.lower()) if w not in STOP}


def document(entry):
    value = {k: deepcopy(entry[k]) for k in FIELDS if k in entry}
    value.update(id=entry['id'], revision=entry.get('revision', 1),
                 status='experimental_candidate_not_validated')
    return value


def recall(library, question, limit=12, max_bytes=12000):
    """Rank by original question and applicability, never recency or test labels."""
    active = [e for e in library if e.get('state', 'active') == 'active']
    query = tokens(question)
    vocab = [tokens(e.get('condition', '') + ' ' + e.get('cause', '')) for e in active]
    frequency = Counter(w for words in vocab for w in words)
    ranked = []
    for entry, words in zip(active, vocab):
        overlap = query & words
        if entry.get('scope', 'conditional') != 'base' and not overlap:
            continue
        score = sum(1 / frequency[w] for w in overlap)
        ranked.append((entry.get('scope') == 'base', score, entry['id'], entry))
    # Reserve room for task-specific experience; do not fill the entire prompt
    # with a long base library. One base rule per owner, up to five in total.
    selected, owners = [], set()
    ranked.sort(key=lambda x: (-x[1], x[2]))
    def append(entry):
        proposal = selected + [document(entry)]
        if len(proposal) <= limit and len(json.dumps(proposal, ensure_ascii=False).encode()) <= max_bytes:
            selected[:] = proposal
            return True
        return False
    for base, _, _, entry in ranked:
        owner = entry.get('role') if entry['kind'] == 'role' else 'routing'
        if base and owner not in owners and len(owners) < 5 and append(entry):
            owners.add(owner)
    chosen = {e['id'] for e in selected}
    for _, _, _, entry in ranked:
        if entry['id'] not in chosen and append(entry):
            chosen.add(entry['id'])
    return selected


def update_errors(entry, available):
    from .strategy_controller import memory_errors
    problems = memory_errors({'updates': [entry]})
    if problems:
        return problems
    action = entry.get('action', 'add')
    if action in ('add', 'revise'):
        if entry.get('scope') not in ('base', 'conditional') or not isinstance(entry.get('cause'), str) or not entry['cause'].strip():
            return ['Experience needs scope base/conditional and a transferable cause, not just an outcome']
        if 'example' in entry and (not isinstance(entry['example'], str) or len(entry['example']) > 400):
            return ['Optional illustrative example must be a short string (at most 400 characters)']
    if action != 'add':
        target = available.get(entry.get('experience_id'))
        if target is None or target.get('state', 'active') != 'active':
            return ['Update must reference an existing active experience from the supplied catalog']
        if action == 'revise' and (entry['kind'], entry.get('role')) != (target['kind'], target.get('role')):
            return ['Revision preserves the experience owner; add a separate experience for a different role']
    return []


def merge(library, memories):
    entries = {e['id']: deepcopy(e) for e in library}
    audit = {'accepted_candidates': [], 'rejected': [], 'validation': 'none; checker is not ground truth'}
    from .strategy_guards import memory_risks
    for sample_id, memory in memories:
        if memory.get('status') != 'candidate':
            audit['rejected'].append({'sample': sample_id, 'reason': memory.get('status', 'missing')})
            continue
        for update in memory.get('updates', []):
            errors = update_errors(update, entries) or memory_risks(update)
            if errors:
                audit['rejected'].append({'sample': sample_id, 'errors': errors})
                continue
            action = update.get('action', 'add')
            rule = {k: deepcopy(update[k]) for k in FIELDS if k in update}
            identity = update.get('experience_id') if action != 'add' else digest(rule)[:20]
            case = {'sample': sample_id, 'evidence_refs': deepcopy(update['evidence_refs']),
                    'historical_trajectory_refs': deepcopy(memory.get('retrieved_trajectory_refs', [])), 'validation_status': 'unvalidated', 'action': action, 'observation': update.get('observation', update.get('reason', ''))}
            if update.get('example'):
                case['example'] = update['example']
            if action == 'add' and identity not in entries:
                entries[identity] = dict(rule, id=identity, revision=1, state='active', validation_status='unvalidated', cases=[], history=[])
            entry = entries[identity]
            if action == 'revise':
                entry['history'].append({'revision': entry['revision'], 'rule': document(entry), 'source_sample': sample_id})
                entry.update(rule, revision=entry['revision'] + 1)
            elif action == 'retire':
                entry['state'] = 'retired'
                entry['retirement_reason'] = update['reason']
            if case not in entry['cases']:
                entry['cases'].append(case)
            audit['accepted_candidates'].append({'id': identity, 'source_sample': sample_id,
                'action': action, 'evidence_refs': update['evidence_refs'], 'status': 'candidate_only'})
    # Retired rules and their history remain in storage; only recall excludes them.
    return list(entries.values()), audit


def store(root, library):
    identity = digest(library)
    path = root / 'controller_learning' / 'libraries' / (identity + '.json')
    if path.exists():
        if transport.read_json(path) != library:
            raise ValueError('Immutable experience library changed')
    else:
        transport.save_json(path, library)
    return identity


def load(root, identity):
    if not isinstance(identity, str) or not re.fullmatch(r'[0-9a-f]{64}', identity):
        raise ValueError('Invalid experience library identity')
    value = transport.read_json(root / 'controller_learning' / 'libraries' / (identity + '.json'))
    if digest(value) != identity:
        raise ValueError('Frozen experience library checksum mismatch')
    return value
