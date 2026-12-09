"""v15 role boundaries and typed answer handoff; no factual answer grading."""
from copy import deepcopy
import json

from .delivery import contract


def enabled(cfg):
    return cfg.get('strategy_controller', {}).get('simple_workflow', False)


def normalize_plan(value):
    """Recover only unambiguous reference packaging; never replace role choices."""
    from .strategy_controller import ROLES
    value = deepcopy(value)
    if not isinstance(value, dict):
        return value, []
    repairs = []
    original = value.get('experience_ids', {})
    ids = dict(original) if isinstance(original, dict) else {}
    nested = ids.pop('role', None)
    if isinstance(nested, dict):
        for role, entries in nested.items():
            if role not in ids:
                ids[role] = entries
            elif ids[role] != entries:
                ids.pop(role)
                repairs.append('omit_conflicting_experience_reference:' + role)
    valid = {r: v for r, v in ids.items() if r in (*ROLES, 'routing')
             and isinstance(v, list) and all(isinstance(i, str) for i in v)}
    if valid != original:
        repairs.append({'kind': 'normalize_or_omit_invalid_experience_references', 'original': original})
    value['experience_ids'] = valid
    # These branches can only introduce a missing role, never masquerade as
    # re-observation of existing structure. Confirmed conflicts use repair.
    branches = value.get('supplement_conditions')
    if isinstance(branches, list):
        kept = []
        for branch in branches:
            if isinstance(branch, dict) and branch.get('role') == 'understand' and 'understand' in value.get('roles', []):
                repairs.append({'kind': 'omit_unexecutable_repeat_understanding', 'branch': branch})
            else:
                kept.append(branch)
        value['supplement_conditions'] = kept
    return value, repairs


def plan_errors(value):
    from .strategy_controller import plan_errors as basic
    from .planned_execution import errors as branches
    if not isinstance(value, dict):
        return ['Return one plan object']
    return basic(value) + branches(value)


def answer_errors(value):
    if not isinstance(value, dict):
        return ['Return {"answer": <native final payload>}']
    if value.get('action'):
        return []  # Execution gate handles unsupported tools without re-solving.
    if 'answer' not in value or value['answer'] is None:
        return ['answer is required; use native object/list/string/number, not a JSON-encoded string']
    if isinstance(value['answer'], str) and not value['answer'].strip():
        return ['answer must not be empty']
    if not isinstance(value.get('coordinate_requests', []), list):
        return ['coordinate_requests must be a list; omit when no mapping is needed']
    return []


def available_branches(task):
    plan = task.state.get('strategy_decisions', {}).get('r00_initial', {}).get('plan', {})
    done = task.state.get('planned_investigations', {})
    return [b for b in plan.get('supplement_conditions', []) if b['id'] not in done
            and not (b.get('evidence_kind') == 'structured_region' and not task.ev.latest('structure'))
            and not (b['role'] == 'understand' and task.ev.latest('structure'))]


def slim_context(task, role, context):
    """Select inputs per role rather than forwarding common execution state."""
    if role == 'strategy':
        return {'task': task.row['question'], 'experience_catalog': deepcopy(task.memory),
                '_strategy_interface': 'adaptive_strategy_simple'}
    common = ('task', 'assigned_task', 'role_experience', 'repair_feedback')
    evidence = ('evidence_directory', 'evidence_manifest', 'primary_evidence_ref',
                'tables', 'subtables', 'current_evidence', 'structure_annotations',
                'table_index', 'structure_available', 'previous_output')
    selected = common + evidence
    if role == 'understand':
        selected = common + ('instruction', 'previous_output')
    elif role == 'select':
        selected += ('evidence_need', 'previous_plan', 'instruction', 'localization_reason')
    elif role in ('solve', 'check'):
        selected += ('tool_result', 'solver_finish_required', 'checker_finish_required',
                     'completion_instruction', 'candidate', 'candidate_ref')
    result = {k: deepcopy(context[k]) for k in selected if k in context and context[k] is not None
              and context[k] != [] and context[k] != {} and context[k] != ''}
    result['task'] = task.row['question']
    if role == 'understand':
        result.pop('task', None)  # Transcribe source faithfully, not target-row answers.
    if role in ('solve', 'check'):
        result['_strategy_interface'] = 'adaptive_solve_simple' if role == 'solve' else 'adaptive_check'
        result['authorized_supplements'] = available_branches(task)
        result['completed_supplements'] = [{'id': b['branch_id'], 'ok': b['result'].get('ok', True),
            'evidence_ref': b['result'].get('evidence_ref')} for b in task.state.get('planned_investigations', {}).values()]
        pages = []
        page = context.get('current_evidence')
        if isinstance(page, dict) and page.get('has_more'):
            from .evidence_progress import add_range
            ranges = task.state.get('evidence_read_ranges', {}).get(role, {}).get(page['evidence_ref'], [])
            ranges, _ = add_range(ranges, page['offset'], page['offset'] + len(page['text']))
            if sum(b - a for a, b in ranges) < page['total_chars']:
                pages.append({'evidence_ref': page['evidence_ref'], 'total_chars': page['total_chars']})
            # Preserve acquired pages, not a truncated tool-history summary.
            acquired = {}
            for request in task.state['requests'].values():
                data = request['result']
                if (request['owner'] == role and request['action'] == 'read_evidence'
                        and data.get('evidence_ref') == page['evidence_ref'] and 'text' in data and not data.get('cache')):
                    acquired[(data['offset'], len(data['text']))] = {
                        k: data[k] for k in ('evidence_ref', 'text', 'offset', 'total_chars', 'has_more', 'next_offset')}
            if acquired:
                result['additional_evidence_pages'] = list(acquired.values())
                latest = result.get('tool_result', {})
                items = [r['result'] for r in latest.get('results', [])] if 'results' in latest else [latest]
                if items and all('text' in data and data.get('evidence_ref') == page['evidence_ref'] for data in items):
                    result.pop('tool_result', None)
        result['readable_pages'] = pages
        if role == 'solve':
            spec = contract(task.row['question'])
            result['answer_delivery'] = {'wrap_answer_field': bool(spec['answer_type']),
                'instruction': 'Submit answer as native JSON data or plain text/HTML. For an explicit task {"answer":...} envelope the host wraps the payload once; do not double-encode.'}
            extraction = task.ev.latest('extraction')
            if extraction:
                item = task.ev.get(extraction)['value']
                result['coordinate_mapping'] = {'extraction_ref': extraction,
                    'subtables': [{k: s[k] for k in ('id', 'source_table_id', 'source_rows', 'source_columns') if k in s}
                                 for s in item.get('subtables', [])],
                    'instruction': 'Local positions are 1-based. Optional coordinate_requests convert only existing answer fields; image crops have no table mapping.'}
        if role == 'check':
            result['candidate'] = {k: v for k, v in context.get('candidate', {}).items()
                                   if k in ('answer', 'key_evidence', 'uncertainties', 'coordinate_mappings')}
    if 'structure_annotations' in result:
        # The transcription is the structure; prose target-row answers can conflict.
        result['structure_annotations'] = {k: v for k, v in result['structure_annotations'].items()
                                           if k in ('units', 'highlights', 'uncertainties', 'logical_coordinates')}
    return result


def capability(task, output, key, owner):
    """Only execute an authorized branch or read actually paginated material."""
    if key in task.state['requests']:
        result = task.state['requests'][key]['result']
        task.state['last_tool_result'] = result
        return result
    action = output.get('action')
    args = output.get('arguments', {})
    if action == 'request_supplement' and isinstance(args, dict):
        branch = next((b for b in available_branches(task) if b['id'] == args.get('branch_id')), None)
        # Completed branch requests still return the existing cached result.
        if not branch:
            plan = task.state['strategy_decisions']['r00_initial']['plan']
            branch = next((b for b in plan.get('supplement_conditions', []) if b['id'] == args.get('branch_id')
                           and b['id'] in task.state.get('planned_investigations', {})), None)
        if branch:
            from .planned_execution import execute
            return execute(task, {'action': 'request_structure' if branch['role'] == 'understand' else 'request_selection',
                                  'arguments': args}, key, owner)
    elif action == 'read_evidence' and isinstance(args, dict):
        pages = slim_context(task, owner, task.context()).get('readable_pages', [])
        if any(p['evidence_ref'] == args.get('evidence_ref') for p in pages):
            from .adaptive_pipeline import AdaptiveTask
            return AdaptiveTask.capability(task, output, key, owner)
    result = {'ok': False, 'new_evidence': False,
              'error': 'Use supplied evidence. Only a listed authorized branch_id or unread paginated artifact is callable; free cell lookup and standalone coordinate tools are unavailable.'}
    task.state['requests'][key] = {'owner': owner, 'action': action, 'arguments': args, 'result': result}
    task.state['last_tool_result'] = result
    task.save()
    return result


def _target(payload, path):
    if not isinstance(path, list):
        raise ValueError('Mapping path must be a list of exact answer keys/indices')
    parent = payload
    for key in path[:-1]:
        if isinstance(parent, list) and (type(key) is not int or key < 0):
            raise ValueError('Mapping list indices must be nonnegative integers')
        if isinstance(parent, dict) and not isinstance(key, str):
            raise ValueError('Mapping object keys must be exact strings')
        parent = parent[key]
    if not path:
        return None, None, payload
    key = path[-1]
    if isinstance(parent, list) and (type(key) is not int or key < 0):
        raise ValueError('Mapping list indices must be nonnegative integers')
    if isinstance(parent, dict) and not isinstance(key, str):
        raise ValueError('Mapping object keys must be exact strings')
    return parent, key, parent[key]


def handoff(task, output):
    """Serialize typed payload and apply explicitly requested coordinate mapping."""
    payload = deepcopy(output['answer'])
    requests = output.get('coordinate_requests', [])
    mappings = []
    paths = []
    for i, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError('Each coordinate request must be an object')
        path = request.get('path')
        try:
            _, _, position = _target(payload, path)
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('Mapping path must name an existing position in answer') from exc
        if (not isinstance(position, list) or len(position) != 2 or
                any(type(v) is not int or v < 1 for v in position)):
            raise ValueError('Mapping field must contain the selected local 1-based [row,column]')
        if any(path[:len(p)] == p or p[:len(path)] == path for p in paths):
            raise ValueError('Coordinate mapping paths must not overlap')
        paths.append(path)
        ref = request.get('extraction_ref')
        item = task.ev.get(ref)
        if item['kind'] != 'extraction':
            raise ValueError('Mapping requires a current extraction, not an image crop')
        structure = next((p for p in item['parents'] if task.ev.get(p)['kind'] == 'structure'), None)
        if not structure:
            raise ValueError('Mapping source structure is unavailable')
        base = request.get('output_base', 1)
        if type(base) is not int or base not in (0, 1):
            raise ValueError('Mapping output_base must be 0 or 1')
        args = {'extraction_id': item['value']['extraction_id'], 'subtable_id': request.get('subtable_id'),
                'direction': 'to_source', 'positions': [position], 'output_base': base}
        from . import transport
        identity = transport.digest(json.dumps({'request': request, 'position': position}, sort_keys=True).encode())[:16]
        result = task.table_tool('solve', 'map_coordinates', args,
                                 f"r{task.state['round']:02d}_answer_map_{identity}", structure)
        if not result.get('ok'):
            raise ValueError('Coordinate mapping failed: ' + json.dumps(result.get('error'), ensure_ascii=False))
        mapped = result['data']['positions'][0]['mapped']['position']
        mappings.append({'path': path, 'extraction_ref': ref, 'local_position': position, 'source_position': mapped})
    # Apply only after every mapping has succeeded. Never partially rewrite an answer.
    for mapping in mappings:
        parent, key, _ = _target(payload, mapping['path'])
        if parent is None:
            payload = mapping['source_position']
        else:
            parent[key] = mapping['source_position']
    if contract(task.row['question'])['answer_type'] and not (isinstance(payload, dict) and 'answer' in payload):
        payload = {'answer': payload}
    answer = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, allow_nan=False)
    value = {k: deepcopy(output[k]) for k in ('key_evidence', 'uncertainties') if k in output}
    value.update(answer=answer, coordinate_mappings=mappings)
    return value


def validation(candidate):
    # No fact, coordinate readback, or task-answer-format grading by the host.
    return candidate, {'delivery': {'errors': [], 'repairs': [], 'scope': 'host_serialization_only'},
                       'structure': {'issues': [], 'scope': 'model_review_only'},
                       'semantic_validation': 'model_review_not_ground_truth'}


def repair_target(task, issue):
    target = issue.get('repair')
    if isinstance(target, dict) and set(target) == {'answer'} and issue.get('source_stage') == 'solve':
        target = 'answer'  # Route to solver; never adopt the embedded replacement.
    elif not isinstance(target, str):
        target = None
    refs = issue.get('evidence_refs', [])
    kinds = {task.ev.get(ref)['kind'] for ref in refs}
    if issue.get('source_stage') == 'solve' and 'candidate' in kinds:
        return 'answer'
    if target in ('structure', 'add_structure') and 'structure' not in kinds and 'candidate' in kinds:
        return 'answer'
    return target
