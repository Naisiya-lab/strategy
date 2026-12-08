"""TabFlash role formats. Parsing only packages decisions made by the model."""
import json
import re
from .protocol import ProtocolError, DECODER

PLAN = """Plan only; never answer or assert table values. Choose optional evidence producers. The host always runs solve then check.
Write one labeled line per field:
ROUTE: none / understand / select / understand,select (choose one)
REASON: why this evidence is needed
For each chosen role write UNDERSTAND: full transcription task or SELECT: localization task. With select, add KIND: image_crop or structured_region. Structured content requires prior understand. Crops are optional visual aids.
Optional SOLVE: or CHECK: assignment. Optional EXPERIENCE: role | catalog ID(s), comma-separated. Optional BRANCH: id | understand/select | when | task | kind (omit kind for understand). Up to four conditional branches; no repeat transcription. Never invent catalog IDs."""
JSON_PLAN = """Return one JSON plan with optional_roles (ordered understand/select, [] allowed), reason, tasks (one instruction per selected role), optional experience_ids (role to list of catalog IDs) and supplement_conditions (up to four objects with id, role, when, task). solve/check are always appended. For select give selection_evidence (branch: evidence_kind), image_crop or structured_region. Initial structured_region needs understand before select. Plan evidence needs without giving answers."""
CHECK = """Compare the delivered answer with the original question and image, one item per requested target. Keep each comparison short. A fact only in evidence notes is missing from the answer. HTML is fallible; an auxiliary crop is optional.
Return JSON with status, items and issues. Each item: target, candidate, observed, location, judgment (match/mismatch/missing/unreadable). Use null for unavailable values. Pass only when every target matches with observed evidence. Use needs_revision for an identified error or uncertain for unresolved evidence.
For passed use issues: []. Otherwise state observation and certainty (confirmed/suspected/propagated). For a confirmed fix give source_stage, repair and evidence_refs with actual artifact IDs: solve/answer, understand/structure or select/selection. After repair check affected targets. Only request listed supplements or readable pages, and never request tools when finish is required."""

def tagged(text):
    plan = {'tasks': {}, 'experience_ids': {}, 'supplement_conditions': []}
    seen = set()
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r'\s*(?:[-*]\s+)?([A-Za-z_]+)\s*[:：]\s*(.+?)\s*', line)
        if not m:
            raise ValueError('Use one labeled field per line; do not include unassigned text.')
        key, val = m[1].lower(), m[2]
        if key in seen and key not in ('branch', 'experience'):
            raise ValueError('Duplicate field: ' + key)
        seen.add(key)
        if key == 'route':
            plan['optional_roles'] = [] if val.lower() == 'none' else [s.strip().lower() for s in val.split(',')]
        elif key == 'reason':
            plan['reason'] = val
        elif key in ('understand', 'select', 'solve', 'check'):
            plan['tasks'][key] = val
        elif key == 'kind':
            plan['selection_evidence'] = val
        elif key == 'branch':
            bits = [s.strip() for s in val.split('|')]
            if len(bits) not in (4, 5) or not all(bits) or (bits[1]=='select') != (len(bits)==5):
                raise ValueError('BRANCH needs id | role | when | task, plus kind only for select.')
            plan['supplement_conditions'].append(dict(zip(('id','role','when','task','evidence_kind'), bits)))
        elif key == 'experience':
            who, sep, ids = val.partition('|')
            who = who.strip()
            ids = [i.strip() for i in ids.split(',')]
            if who not in ('understand','select','solve','check','routing') or not sep or not all(ids) or who in plan['experience_ids']:
                raise ValueError('EXPERIENCE needs one role | catalog IDs per role.')
            plan['experience_ids'][who] = ids
        else:
            raise ValueError('Unknown field: ' + key)
    if 'route' not in seen:
        raise ValueError('Explicit ROUTE required; use none for no optional roles.')
    if set(plan['tasks']).intersection(('understand','select')).difference(plan['optional_roles']):
        raise ValueError('Role assignment conflicts with ROUTE.')
    return plan

def review(value):
    if not isinstance(value, dict):
        raise ValueError('Return one review object.')
    if value.get('action') in ('read_evidence','request_supplement','tool_batch') and 'status' not in value:
        return value
    if 'action' in value:
        raise ValueError('Separate tool requests from final judgments.')
    items = value.get('items')
    issues = value.get('issues')
    if not isinstance(items,list) or not items or not isinstance(issues,list):
        raise ValueError('Final review requires items and issues arrays.')
    if value.get('status') != 'passed' and not issues:
        raise ValueError('Describe the unresolved gap or error in issues.')
    facts = []
    for i in items:
        keys = ('target','candidate','observed','location','judgment')
        if not isinstance(i,dict) or not all(k in i for k in keys):
            raise ValueError('Incomplete comparison item.')
        def present(k):
            return isinstance(i[k],str) and bool(i[k].strip())
        j = i['judgment']
        if not present('target') or j not in ('match','mismatch','missing','unreadable') or any(i[k] is not None and not present(k) for k in keys[1:4]):
            raise ValueError('Invalid comparison target, value or judgment.')
        if j in ('match','mismatch') and not all(present(k) for k in keys[1:4]):
            raise ValueError('Observed comparison requires candidate, observed and location.')
        if value.get('status') == 'passed' and j != 'match':
            raise ValueError('passed conflicts with a nonmatching item.')
        facts.append(json.dumps(i, ensure_ascii=False))
    for issue in issues:
        if not isinstance(issue,dict):
            raise ValueError('Expected issue object.')
        if issue.get('certainty')=='confirmed' and value.get('status')=='needs_revision':
            if (issue.get('source_stage'),issue.get('repair')) not in (('solve','answer'),('understand','structure'),('select','selection')) or not isinstance(issue.get('evidence_refs'), list) or not issue['evidence_refs']:
                raise ValueError('Confirmed repair needs source_stage, repair and artifact evidence_refs.')
    return dict(value, checked_facts=facts[:6])

def decode(text, interface, mode, legacy, previous_text=None):
    try:
        if interface == 'adaptive_strategy_evidence' and mode == 'json_examples':
            clean = (text or '').strip()
            fence = re.fullmatch(r'```(?:json|text)?\s*\n(.*?)\s*```', clean, re.I|re.S)
            if fence:
                clean = fence[1].strip()
            if not isinstance(DECODER.decode(clean), dict):
                raise ValueError('One JSON plan object required.')
            return legacy(clean, interface)
        if interface == 'adaptive_strategy_evidence' and mode == 'tagged' and isinstance(text,str) and not text.lstrip().startswith(('{','`')):
            try:
                return _pack(tagged(text), interface, legacy, 'extract_labeled_plan')
            except ValueError:
                # A field-only reply can complete an earlier tagged plan. Parsing
                # the concatenation rejects conflicting/duplicate singleton fields.
                if previous_text and not previous_text.lstrip().startswith(('{','`')):
                    return _pack(tagged(previous_text + '\n' + text), interface, legacy, 'complete_labeled_plan')
                raise
        if interface == 'adaptive_check_evidence' and isinstance(text,str):
            clean = text.strip()
            fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',clean,re.S|re.I)
            return _pack(review(DECODER.decode(fence[1] if fence else clean)),interface,legacy,'validate_target_items')
    except ValueError as exc:
        raise ProtocolError([str(exc)],interface) from exc
    return legacy(text,interface)

def _pack(obj, interface, legacy, event):
    result, repairs = legacy(json.dumps(obj,ensure_ascii=False),interface)
    return result, [event] + repairs
