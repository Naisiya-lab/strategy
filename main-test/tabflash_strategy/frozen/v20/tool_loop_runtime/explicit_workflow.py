"""v16 explicit role and selection contracts; never grade answer facts."""
from copy import deepcopy
from .protocol import ProtocolError


def normalize(value, role):
    value = deepcopy(value)
    if not isinstance(value, dict):
        return value, []
    if role == 'adaptive_strategy_fixed':
        optional = value.get('optional_roles')
        if not isinstance(optional, list) or any(r not in ('understand', 'select') for r in optional) or len(set(optional)) != len(optional):
            raise ProtocolError(['optional_roles must contain unique understand/select only; [] is valid'], role)
        if optional == ['select', 'understand']:
            raise ProtocolError(['When both optional roles are needed, order understand before select'], role)
        value['roles'] = optional + ['solve', 'check']
        tasks = value.setdefault('tasks', {})
        if isinstance(tasks, dict):
            tasks.setdefault('solve', 'Answer the original question using supplied evidence; independently establish required facts.')
            tasks.setdefault('check', 'Verify the answer against the original question and image, including positions and required coverage.')
        value.setdefault('supplement_conditions', [])
        from .simple_workflow import normalize_plan
        value, audit = normalize_plan(value)
        return value, ['append_fixed_solve_check'] + audit
    if role == 'adaptive_select_explicit' and value.get('evidence_mode') == 'structured_region':
        regions = value.get('regions')
        if not isinstance(regions, list) or not regions:
            raise ProtocolError(['structured_region needs explicit nonempty regions'], role)
        converted = []
        for i, region in enumerate(regions):
            if not isinstance(region, dict):
                raise ProtocolError(['Each region must be an object'], role)
            names = ('row_start', 'row_end', 'column_start', 'column_end')
            if any(type(region.get(k)) is not int or region[k] < 1 for k in names):
                raise ProtocolError(['Use positive integer row_start,row_end,column_start,column_end; no enumerated rows/columns. Separate disjoint regions.'], role)
            if region['row_start'] > region['row_end'] or region['column_start'] > region['column_end']:
                raise ProtocolError(['Region start must not exceed end'], role)
            if 'rows' in region or 'columns' in region:
                raise ProtocolError(['Do not mix endpoint fields with rows/columns arrays'], role)
            if not isinstance(region.get('source_table_id'), str) or not region['source_table_id']:
                raise ProtocolError(['source_table_id must identify a supplied table'], role)
            converted.append({'id': 's' + str(i + 1), 'source_table_id': region['source_table_id'],
                'rows': [region['row_start'], region['row_end']],
                'columns': [region['column_start'], region['column_end']]})
        value['regions'] = converted
        return value, ['convert_explicit_endpoints_to_tool_bounds']
    return value, []


def outcome(result):
    tool = result.get('tool_response') or {}
    return {'ok': result.get('ok', True), 'execution': result.get('execution', 'executed' if result.get('ok', True) else 'failed'),
            'evidence_ref': result.get('evidence_ref'), 'selection_ref': result.get('selection_ref'),
            'error': result.get('error') or tool.get('error'),
            'requested_task':result.get('requested_task'), 'requested_evidence':result.get('requested_evidence'),
            'actual_artifact_kind':result.get('actual_artifact_kind'), 'actual_return_to':result.get('actual_return_to'),
            'new_content':result.get('new_content'), 'duplicate_content':result.get('duplicate_content'),
            'evidence_resolves_question':result.get('evidence_resolves_question'),
            'fallback': result.get('fallback'), 'attempts': result.get('selection_attempts', [])}


def select(task, need, key, base_select):
    """One bounded correction, persisted with distinct invocation/tool keys."""
    records = task.state.setdefault('selection_outcomes', {})
    if key in records:
        return records[key]
    def attempt(operation):
        try:
            return base_select(need, operation)
        except ProtocolError as exc:
            return {'ok': False, 'error': {'code': 'SELECTION_INTERFACE', 'message': str(exc)},
                    'evidence_ref': task.ev.latest('structure') or task.ev.latest('original_image')}
    prior_refs = {e['evidence_ref'] for e in task.ev.directory()}
    if task.options.get('evidence_contract'):
        task.ev.deduplicate_content = True
    first = attempt(key)
    if first.get('ok', True):
        result = dict(first, ok=True, execution='executed')
    else:
        error = outcome(first)['error']
        task.state['selection_feedback'] = {'previous_error': error,
            'instruction': 'Correct the selection parameters using the supplied evidence. Use explicit start/end fields; disjoint regions are separate. Do not change table contents.'}
        task.save()
        try:
            second = attempt(key + '_parameter_retry')
        finally:
            task.state.pop('selection_feedback', None)
            task.save()
        result = dict(second, ok=second.get('ok', True),
            execution='corrected' if second.get('ok', True) else 'failed',
            selection_attempts=[outcome(first), outcome(second)])
        if not result['ok']:
            result['error'] = outcome(second)['error']
            result['fallback'] = ('use_available_full_structure' if task.ev.latest('structure') else 'use_original_image') + '; selection_failed'
    if task.options.get('evidence_contract'):
        from .evidence_contract import execution_facts
        result = execution_facts(task, result, need, prior_refs)
    records[key] = result
    task.save()
    return result
