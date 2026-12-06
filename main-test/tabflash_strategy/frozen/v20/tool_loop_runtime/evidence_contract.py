"""Evidence modality contracts and exact content reuse; no visual truth inference."""
import json
from .protocol import ProtocolError

KINDS = ('image_crop', 'structured_region')

def validate_plan(value):
    if not isinstance(value, dict):
        raise ProtocolError(['Return one strategy object'], 'adaptive_strategy_evidence')
    if 'select' in value.get('optional_roles', []) and value.get('selection_evidence') not in KINDS:
        raise ProtocolError(['Initial select requires selection_evidence: image_crop or structured_region'], 'adaptive_strategy_evidence')
    roles = value.get('optional_roles', [])
    if 'select' in roles and value.get('selection_evidence') == 'structured_region':
        if 'understand' not in roles or roles.index('understand') > roles.index('select'):
            raise ProtocolError(['Initial structured_region requires understand BEFORE select. Without transcription, select can use image_crop. Choose an executable plan; the host will not add roles.'], 'adaptive_strategy_evidence')
    for b in value.get('supplement_conditions', []):
        if isinstance(b, dict) and b.get('role') == 'select' and b.get('evidence_kind') not in KINDS:
            raise ProtocolError(['Each select branch requires evidence_kind: image_crop or structured_region'], 'adaptive_strategy_evidence')

def enforce(task, output):
    wanted = task.state.get('strategy_plan', {}).get('selection_evidence')
    actual = output.get('evidence_mode')
    if (wanted == 'image_crop' and actual != 'image_region') or (wanted == 'structured_region' and actual not in ('structured_region', 'full_structure')):
        raise ProtocolError([f'Required evidence is {wanted}; returned {actual}. For image_crop return image_region bbox regions from ORIGINAL pixels, never HTML. For structured_region return explicit row/column bounds or full_structure.'], 'adaptive_select_explicit')

def signature(ev, kind, value, parents):
    if kind == 'extraction':
        source = [p for p in parents if ev.get(p)['kind'] == 'structure']
        if not source:return None
        regions = sorted(set(json.dumps([s['source_table_id'], s['source_rows'], s['source_columns']], sort_keys=True) for s in value['subtables']))
        return [kind, source, regions]
    if kind == 'crop':
        return [kind, list(parents), value['pixel_bbox']]
    if kind == 'crop_set':
        return [kind, sorted(set(value['crop_refs']))]
    return None

def execution_facts(task, result, need, prior_refs):
    ref = result.get('evidence_ref')
    actual = task.ev.get(ref)['kind'] if ref else None
    ok = result.get('ok', True)
    new = bool(ok and ref and ref not in prior_refs and actual in ('extraction','crop','crop_set'))
    result.update(requested_task=need, requested_evidence=task.state.get('strategy_plan',{}).get('selection_evidence'),
                  actual_artifact_kind=actual, actual_return_to='solve', new_content=new, new_evidence=new,
                  duplicate_content=bool(ok and ref in prior_refs),
                  evidence_resolves_question='not_determined_by_program')
    return result
