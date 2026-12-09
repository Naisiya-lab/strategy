"""Immutable strategy versions and explicit engineering/validation snapshots.

Production publication is deliberately unavailable until a validated release gate exists.
"""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from .storage import digest, immutable_json, read, safe_id, Objects

ROLES = {'understand', 'select', 'solve', 'check'}


def has_experience(value):
    """Our stored lessons require a condition, procedure and supporting observation."""
    return isinstance(value, dict) and all(
        isinstance(value.get(name), str) and value[name].strip()
        for name in ('cue', 'lesson', 'evidence'))


def validate_entry(entry):
    required = {'strategy_id', 'title', 'target_roles', 'experience', 'trigger_terms',
                'exclusion_terms', 'required_inputs', 'compatibility', 'evidence_refs',
                'conflicts', 'task_types', 'origin', 'parent_version'}
    if not isinstance(entry, dict) or not required <= set(entry) or set(entry)-required-{'support_ref', 'scopes', 'role_lessons'}:
        raise ValueError('Strategy fields must be exactly: ' + ', '.join(sorted(required)))
    if 'role_lessons' in entry:
        lessons=entry['role_lessons']
        if not isinstance(lessons,dict) or not set(lessons)<=set(entry['target_roles']) or any(
                not isinstance(v,str) or not v.strip() for v in lessons.values()):
            raise ValueError('role_lessons must map target roles to nonempty procedures')
    safe_id(entry['strategy_id'])
    if 'scopes' in entry:
        from .domains import DOMAINS
        if not isinstance(entry['scopes'], list) or not entry['scopes'] or not set(entry['scopes']) <= set(DOMAINS)|{'shared'}:
            raise ValueError('Invalid strategy scopes')
    if not isinstance(entry['title'], str) or not entry['title'].strip():
        raise ValueError('Strategy title is required')
    if not has_experience(entry['experience']):
        raise ValueError('Harness experience requires nonempty cue, lesson and evidence')
    if set(entry['experience']) != {'cue', 'lesson', 'evidence'}:
        raise ValueError('Unexpected experience fields')
    for field in ('target_roles', 'trigger_terms', 'exclusion_terms', 'required_inputs',
                  'evidence_refs', 'conflicts', 'task_types'):
        if not isinstance(entry[field], list) or any(not isinstance(v, str) or not v.strip() for v in entry[field]):
            raise ValueError('Expected nonempty string items in ' + field)
    if not entry['target_roles'] or not set(entry['target_roles']) <= ROLES:
        raise ValueError('Unknown or empty target roles')
    if not entry['trigger_terms'] or not entry['evidence_refs']:
        raise ValueError('Explicit triggers and evidence references are required')
    if entry['origin'] not in ('human_engineering', 'maintenance_candidate'):
        raise ValueError('Unknown strategy origin')
    compatibility = entry['compatibility']
    if not isinstance(compatibility, dict) or not {'protocol','models'}<=set(compatibility) or set(compatibility)-{'protocol','models','interfaces'}:
        raise ValueError('Compatibility requires protocol and explicit model IDs')
    if 'interfaces' in compatibility:
        interfaces=compatibility['interfaces']
        allowed=ROLES|{'select_direct','solve_direct','check_final','understand_final'}|{'adaptive_'+role for role in ROLES}
        if not isinstance(interfaces,list) or not interfaces or any(i not in allowed for i in interfaces):
            raise ValueError('Unknown or empty compatible interfaces')
    if not isinstance(compatibility['protocol'], str) or not compatibility['protocol']:
        raise ValueError('Protocol is required')
    if not isinstance(compatibility['models'], list) or not compatibility['models'] or any(
            not isinstance(m, str) or not m or m == '*' for m in compatibility['models']):
        raise ValueError('Explicit compatible models are required')
    if entry['parent_version'] is not None:
        safe_id(entry['parent_version'])


class StrategyLibrary:
    def __init__(self, root):
        self.root = Path(root)

    def put(self, entry, *, separate_support=False):
        if separate_support:
            from copy import deepcopy
            entry = deepcopy(entry)
            support = {'evidence':entry['experience']['evidence'], 'evidence_refs':entry['evidence_refs']}
            entry['support_ref'] = Objects(self.root/'support').put(support)
            entry['experience']['evidence'] = 'Supporting observations are stored in support_ref; read on demand.'
        validate_entry(entry)
        parent = entry['parent_version']
        if parent:
            prior = self.version(parent)
            if prior['strategy_id'] != entry['strategy_id']:
                raise ValueError('Revision belongs to a different strategy')
        version = digest(entry)
        immutable_json(self.root/'versions'/(version+'.json'), entry)
        return version

    def version(self, version):
        value = read(self.root/'versions'/(safe_id(version)+'.json'))
        validate_entry(value)
        if digest(value) != version:
            raise ValueError('Strategy version hash mismatch')
        if 'support_ref' in value:
            Objects(self.root/'support').verify(value['support_ref'])
        return value

    def support(self, version):
        entry = self.version(version)
        if 'support_ref' in entry:
            return Objects(self.root/'support').get(entry['support_ref'])
        return {'evidence':entry['experience']['evidence'], 'evidence_refs':entry['evidence_refs']}

    def propose(self, operation_id, operation, versions, reason, evidence_refs):
        if operation not in ('add', 'revise', 'merge', 'retire', 'unchanged'):
            raise ValueError('Unknown maintenance operation')
        if not reason or not evidence_refs:
            raise ValueError('Reason and evidence required')
        for version in versions:
            self.version(version)
        value = {'operation_id': safe_id(operation_id), 'operation': operation,
                 'versions': versions, 'reason': reason, 'evidence_refs': evidence_refs,
                 'status': 'proposed'}
        immutable_json(self.root/'proposals'/(safe_id(operation_id)+'.json'), value)
        return value

    def snapshot(self, versions, *, purpose, review_ref):
        if purpose not in ('engineering', 'validation'):
            raise ValueError('Production publication requires the independent validation gate')
        if not isinstance(review_ref, str) or not review_ref.strip():
            raise ValueError('Review or evaluation protocol reference required')
        entries = [self.version(v) for v in versions]
        if len({e['strategy_id'] for e in entries}) != len(entries):
            raise ValueError('Only one version of each strategy per snapshot')
        if purpose == 'engineering' and any(e['origin'] != 'human_engineering' for e in entries):
            raise ValueError('Engineering snapshots only accept human engineering examples')
        value = {'schema': 'strategy_snapshot_v1', 'purpose': purpose,
                 'versions': sorted(versions), 'review_ref': review_ref}
        snapshot_id = digest(value)
        immutable_json(self.root/'snapshots'/(snapshot_id+'.json'), value)
        return snapshot_id

    def bundle(self, snapshot_id):
        snapshot = read(self.root/'snapshots'/(safe_id(snapshot_id)+'.json'))
        if digest(snapshot) != snapshot_id:
            raise ValueError('Snapshot hash mismatch')
        return {'snapshot_id': snapshot_id, 'snapshot': snapshot,
                'entries': {v: self.version(v) for v in snapshot['versions']}}

    def rebuild_index(self):
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root/'index.sqlite'
        with closing(sqlite3.connect(target)) as db, db:
            db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS strategies USING fts5(version UNINDEXED, strategy_id UNINDEXED, text)')
            db.execute('DELETE FROM strategies')
            for path in sorted((self.root/'versions').glob('*.json')):
                entry = self.version(path.stem)
                text = ' '.join([entry['title'], *entry['experience'].values(), *entry['trigger_terms']])
                db.execute('INSERT INTO strategies VALUES (?,?,?)', (path.stem, entry['strategy_id'], text))
        return str(target)


def freeze_config(cfg):
    """Bind explicit immutable snapshot content before the experiment config is frozen."""
    options = cfg.get('strategy', {})
    if not options.get('enabled', False):
        return
    if cfg.get('experiment', {}).get('mode') == 'baseline':
        raise ValueError('Direct baseline cannot enable strategies')
    if not cfg.get('evidence', {}).get('enabled', True):
        raise ValueError('Strategy loading requires evidence records')
    for field in ('library', 'snapshot_id', 'mode', 'max_items', 'max_utf8_bytes'):
        if field not in options:
            raise ValueError('Enabled strategy config requires ' + field)
    if options['mode'] not in ('engineering', 'validation', 'production', 'online'):
        raise ValueError('Unknown strategy loading mode')
    for field in ('max_items', 'max_utf8_bytes'):
        if type(options[field]) is not int or options[field] < 0:
            raise ValueError('Invalid strategy limit: ' + field)
    bundle = StrategyLibrary(options['library']).bundle(options['snapshot_id'])
    if options['mode']=='online' and not cfg.get('online_strategy',{}).get('enabled',False):
        raise ValueError('Online snapshot requires online execution mode')
    if bundle['snapshot']['purpose'] != options['mode']:
        raise ValueError('Snapshot purpose does not match run mode')
    if options['mode']=='production':
        from .compatibility import current_binding
        releases=Path(options['library'])/'releases'
        if not bundle['snapshot'].get('validation_report') or not any(
                read(p).get('snapshot_id')==options['snapshot_id'] for p in releases.glob('*.json')):
            raise ValueError('Production snapshot has no validated release history')
        if bundle['snapshot'].get('execution_binding')!=current_binding(cfg):
            raise ValueError('Strategy execution compatibility changed (model/revision, prompts, tools, input layout, or budgets); validate a new snapshot')
    if 'bundle' in options and options['bundle'] != bundle:
        raise ValueError('Previously frozen strategy bundle changed')
    options['bundle'] = bundle
