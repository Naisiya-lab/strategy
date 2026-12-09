"""Model-facing convenience forms, converted to our immutable storage schema.

No upstream runtime dependency. Normalization never creates evidence or an
applicability condition; provenance and version bookkeeping belong to code.
"""
from copy import deepcopy
import json
import re

from .storage import digest
from tool_loop_runtime.protocol import VERSION
from tool_loop_runtime.wire_json import _object_spans


def _maintenance_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result and result[key] != value:
            if key == 'proposals' and isinstance(value, list) and isinstance(result[key], list) and value and result[key]:
                result[key] += [p for p in value if p not in result[key]]
                continue
            raise ValueError('Conflicting duplicate JSON key: ' + key)
        result[key] = value
    return result


MAINTENANCE_DECODER = json.JSONDecoder(object_pairs_hook=_maintenance_pairs)


def parse_reply(text):
    text = text.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.S | re.I)
    if fenced:
        text = fenced.group(1)
    try:
        value = MAINTENANCE_DECODER.decode(text)
    except ValueError:
        spans = list(_object_spans(text))
        if len(spans) != 1:
            raise
        start, end = spans[0]
        value = MAINTENANCE_DECODER.decode(text[start:end])
    if not isinstance(value, dict):
        raise ValueError('Maintenance response must be an object')
    return value


def resolve_version(value, known):
    """Resolve an exact version or unique identity within this frozen snapshot only."""
    if value in known:
        return value
    matches=[v for v,e in known.items() if e['strategy_id']==value]
    if len(matches)>1:
        raise ValueError('Ambiguous strategy identity; supply a version')
    return matches[0] if matches else value


def normalize_reply(value, known, cfg, allowed_refs=()):
    """Accept compact lessons and legacy proposals without guessing their meaning."""
    value = deepcopy(value)
    def reference(value):
        if not isinstance(value, str) or value in allowed_refs:
            return value
        if value.startswith('strategy:'):
            expanded='strategy:'+str(resolve_version(value[len('strategy:'):],known))
            if expanded in allowed_refs:
                return expanded
        expanded = value.replace(':event:', ':', 1)
        if expanded in allowed_refs:
            return expanded
        matches = [ref for ref in allowed_refs if ':' not in value and ref.rsplit(':',1)[-1] == value]
        return matches[0] if len(matches) == 1 else value
    value.setdefault('action', 'propose' if 'proposals' in value else None)
    value.setdefault('no_change_reason', '')
    # Compatibility with saved v3 responses only. No separate observation channel:
    # retain original bytes in call evidence; optional prose can explain a no-op.
    legacy=value.pop('observations', None)
    if value.get('action')=='propose':
        value.setdefault('proposals',[])
    # A source-free explicit no-op cannot alter the library and needs no invented
    # observation. Preserve its prose in the decision, not as a published lesson.
    retained=[]
    for proposal in value.get('proposals', []):
        if isinstance(proposal,dict) and proposal.get('operation')=='unchanged' and not proposal.get('sources'):
            if proposal.get('entry') is not None:
                raise ValueError('Unchanged cannot create content')
            value.setdefault('unchanged_decisions',[]).append(deepcopy(proposal))
            if not value.get('no_change_reason'):
                value['no_change_reason']=proposal.get('reason') or 'Explicitly chose no strategy update.'
        else:
            retained.append(proposal)
    if 'proposals' in value:value['proposals']=retained
    if not value.get('proposals') and not value.get('no_change_reason'):
        texts=[o.get('text') for o in legacy if isinstance(o,dict) and isinstance(o.get('text'),str) and o['text'].strip()] if isinstance(legacy,list) else []
        value['no_change_reason']='\n'.join(texts) or 'No strategy update proposed.'
    for proposal in value.get('proposals', []):
        if not isinstance(proposal, dict):
            raise ValueError('Each proposal must be an object')
        operation = proposal.setdefault('operation', 'add')
        if proposal.get('sources') is None:
            proposal['sources'] = []
        for key in ('sources', 'evidence_refs', 'observed_facts', 'confounders'):
            if isinstance(proposal.get(key), str):
                proposal[key] = [proposal[key]]
        proposal['sources']=[resolve_version(v,known) for v in proposal['sources']]
        entry = proposal.get('entry')
        if entry is None and operation not in ('retire', 'unchanged'):
            entry = {key: proposal[key] for key in (
                'experience', 'target_roles', 'trigger_terms', 'exclusion_terms',
                'required_inputs', 'conflicts', 'role_lessons') if key in proposal}
            proposal['entry'] = entry
        if isinstance(entry, dict):
            for key in ('target_roles', 'trigger_terms', 'exclusion_terms', 'required_inputs', 'conflicts', 'evidence_refs'):
                if isinstance(entry.get(key), str):
                    entry[key] = [entry[key]]
            for record in (proposal, entry):
                if isinstance(record.get('evidence_refs'), list):
                    record['evidence_refs'] = [reference(ref) for ref in record['evidence_refs']]
            refs = proposal.get('evidence_refs', entry.get('evidence_refs', []))
            if 'evidence_refs' in proposal and 'evidence_refs' in entry and set(refs) != set(entry['evidence_refs']):
                raise ValueError('Conflicting proposal and entry evidence_refs; provide one consistent list')
            proposal['evidence_refs'] = refs
            entry['evidence_refs'] = refs
            source = proposal['sources'][0] if operation == 'revise' and len(proposal['sources']) == 1 else None
            prior = known.get(source, {})
            experience = deepcopy(entry.get('experience') or {})
            if isinstance(experience, dict):
                for key in ('cue', 'lesson', 'evidence'):
                    candidates = [record[key] for record in (entry, proposal) if record.get(key) is not None]
                    for candidate in candidates:
                        if key in experience and experience[key] != candidate:
                            if key == 'evidence' and isinstance(experience[key], str) and isinstance(candidate, str):
                                experience[key] += '\nAdditional evidence description:\n' + candidate
                                continue
                            raise ValueError('Conflicting experience field: ' + key)
                        experience[key] = candidate
                entry['experience'] = experience
                lessons=entry.get('role_lessons')
                roles=entry.get('target_roles',[])
                if not experience.get('lesson') and isinstance(lessons,dict) and roles and set(lessons)==set(roles) and all(
                        isinstance(text,str) and text.strip() for text in lessons.values()):
                    # Lossless storage rendering only. Injection continues to select
                    # the individual role's original procedure, never this joined text.
                    experience['lesson']='\n'.join(role+': '+lessons[role] for role in roles)
            if not isinstance(experience, dict):
                raise ValueError('experience needs cue, lesson and evidence')
            if not refs:
                # Only complete, explicitly written references already read in this session.
                prose = experience.get('evidence', '')
                if isinstance(prose, str):
                    refs = sorted(ref for ref in allowed_refs if re.search(
                        r'(?<![\w:])' + re.escape(ref) + r'(?![\w:])', prose))
                    proposal['evidence_refs'] = entry['evidence_refs'] = refs
            entry.setdefault('strategy_id', prior.get('strategy_id') or 'lesson_'+digest(experience)[:20])
            entry.setdefault('title', experience.get('cue', '')[:120])
            entry.setdefault('parent_version', source)
            entry['origin'] = 'maintenance_candidate'
            if len(entry.get('target_roles', [])) != 1:
                raise ValueError('Each experience targets exactly one role; supporting evidence may be shared')
            entry['compatibility'] = {'protocol': VERSION, 'models': sorted(set(cfg['models'].values()))}
            domain = cfg.get('online_strategy', {}).get('domain')
            if domain:
                # Scope is publication metadata, never inferred from model-generated labels.
                entry['scopes'] = [domain]
            if 'understand' in entry.get('target_roles', []):
                raise ValueError('Image transcription is fixed; target select, solve or check instead, or propose no change')
            for key in ('exclusion_terms', 'required_inputs', 'conflicts', 'task_types'):
                entry.setdefault(key, [])
            # Legacy optional annotations are not part of the persisted experience.
            if isinstance(experience, dict):
                entry['experience'] = {k: experience[k] for k in ('cue', 'lesson', 'evidence') if k in experience}
            # Model prose is not an executable JSON field path. Preserve it in the
            # condition instead of turning guessed field names into silent vetoes.
            requirements = entry.get('required_inputs', [])
            if requirements:
                if not isinstance(requirements, list) or any(not isinstance(v,str) for v in requirements):
                    raise ValueError('Evidence requirements must be text')
                entry['experience']['cue'] = entry['experience'].get('cue','') + '\nRequired evidence: ' + '; '.join(requirements)
                entry['required_inputs'] = []
            proposal.setdefault('observed_facts', [experience['evidence']] if experience.get('evidence') else [])
        proposal.setdefault('entry', None)
        proposal.setdefault('evidence_refs', [])
        proposal.setdefault('observed_facts', [])
        proposal.setdefault('hypothesis', '')
        proposal.setdefault('confounders', [])
        # Exact repeated instructions need no new version; semantic similarity
        # alone never merges or broadens experience.
        entry=proposal.get('entry')
        if proposal['operation'] in ('add','revise') and isinstance(entry,dict):
            def key(e):
                return (tuple(sorted(e.get('target_roles',[]))),tuple(sorted(e.get('scopes',[]))),
                        tuple(e.get('exclusion_terms',[])),tuple(e.get('trigger_terms',[])),
                        tuple(e.get('conflicts',[])),tuple(sorted(e.get('role_lessons',{}).items())),
                        tuple(' '.join(e.get('experience',{}).get(k,'').split()) for k in ('cue','lesson')))
            candidates=known if proposal['operation']=='add' else {v:known[v] for v in proposal['sources'] if v in known}
            match=next((v for v,e in candidates.items() if key(e)==key(entry)),None)
            if match:
                proposal.update(operation='unchanged',sources=[match],entry=None)
    return value
