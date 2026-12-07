"""Compact adaptive role interfaces; never infer missing facts."""
import json

MODES = {'original_image', 'image_region', 'full_structure', 'structured_region'}
REQUESTS = {'request_structure', 'request_selection', 'request_supplement', 'inspect_cells', 'map_coordinates', 'read_evidence'}


def errors(interface, value):
    if not isinstance(value, dict):
        return ['Return one object']
    role = interface.removeprefix('adaptive_')
    if role == 'check_evidence':
        if value.get('action'):
            return errors('adaptive_check', value)
        checks = value.get('checked_facts')
        if not isinstance(checks, list) or not 1 <= len(checks) <= 6 or any(not isinstance(c, str) or not c.strip() for c in checks):
            return ['checked_facts requires 1..6 short strings describing checks actually performed, or the concrete inability to verify; do not invent checks']
        if any('brief actual check with source location' in c.casefold() for c in checks):
            return ['Replace the copied placeholder with an actual comparison or a specific unresolved gap']
        return errors('adaptive_check', value)
    if role == 'select_explicit':
        return errors('adaptive_select', value)
    if role in ('strategy_simple', 'strategy_fixed', 'strategy_evidence'):
        from .simple_workflow import plan_errors
        return plan_errors(value)
    if role == 'solve_simple':
        from .simple_workflow import answer_errors
        return answer_errors(value)
    if role == 'strategy_initial_planned':
        from .strategy_controller import decision_errors
        from .planned_execution import errors as plan_errors
        return decision_errors(value, True) + plan_errors(value)
    if role == 'understand_supplement':
        observations = value.get('observations')
        if not isinstance(observations, list) or not observations:
            return ['observations must contain factual checks; unresolved checks are allowed']
        for item in observations:
            if not isinstance(item, dict) or any(not isinstance(item.get(k), str) or not item[k].strip() for k in ('question', 'finding', 'image_location')) or item.get('status') not in ('observed', 'uncertain', 'contradicts_structure'):
                return ['Each observation requires question, finding, image_location strings and status observed/uncertain/contradicts_structure']
        if 'tables' in value:
            return ['Supplement is an observation, not a replacement coordinate table; do not return tables']
        return []
    if role in ('strategy', 'strategy_memory', 'strategy_initial', 'strategy_adjustment'):
        from .strategy_controller import plan_errors, memory_errors, decision_errors
        if role in ('strategy_initial', 'strategy_adjustment'):
            return decision_errors(value, role == 'strategy_initial')
        return plan_errors(value) if role == 'strategy' else memory_errors(value)
    action = value.get('action')
    if action in REQUESTS or action == 'tool_batch':
        if role not in ('solve', 'check'):
            return ['Only solve/check can request capabilities']
        # Argument mistakes belong to tool feedback, not answer-format repair.
        if action == 'tool_batch' and not isinstance(value.get('tool_calls'), list):
            return ['tool_calls must be a list']
        return []
    if role == 'understand':
        tables = value.get('tables')
        if not isinstance(tables, list) or not tables or any(not isinstance(t, dict) or not isinstance(t.get('id'), str) or not isinstance(t.get('html'), str) for t in tables):
            return ['tables needs nonempty [{id, html}]']
    elif role == 'select':
        if value.get('evidence_mode') not in MODES:
            return ['evidence_mode must be original_image/image_region/full_structure/structured_region']
        if not isinstance(value.get('scope'), (str, dict)):
            return ['scope must describe required evidence or provide explicit bounds']
        if value['evidence_mode'] == 'image_region':
            scope = value.get('scope')
            legacy = value.get('bbox', value.get('image_region_bbox', scope.get('bbox') if isinstance(scope, dict) else None))
            regions = value.get('regions') or ([{'bbox': legacy, 'purpose': 'Relevant evidence'}] if legacy is not None else [])
            if not isinstance(regions, list) or not 1 <= len(regions) <= 6:
                return ['image_region requires 1..6 regions [{bbox:[left,top,right,bottom],purpose:string}]; consolidate regions explicitly if over budget']
            for region in regions:
                if not isinstance(region, dict):
                    return ['Each image region must be an object']
                bounds = region.get('bbox')
                if (not isinstance(bounds, list) or len(bounds) != 4
                        or any(type(x) not in (int, float) for x in bounds)
                        or not (0 <= bounds[0] < bounds[2] <= 1 and 0 <= bounds[1] < bounds[3] <= 1)):
                    return ['image_region requires numeric bbox:[left,top,right,bottom] normalized to 0..1']
                if not isinstance(region.get('purpose'), str) or not region['purpose'].strip():
                    return ['Every image region needs a purpose describing evidence scope, not an answer']
        if 'regions' in value and not isinstance(value['regions'], list):
            return ['regions must be a list']
        if 'output_requirement' in value and not isinstance(value['output_requirement'], str):
            return ['output_requirement must be text copied from the question requirements']
    elif role == 'solve':
        if not isinstance(value.get('answer'), str):
            return ['answer must be a string containing the requested final answer']
        if '{{coord:' in value.get('answer', ''):
            return ['Resolve coordinate requests before submitting the final answer; no placeholders']
    elif role == 'check':
        if value.get('status') not in ('passed', 'needs_revision', 'uncertain'):
            return ['status must be passed/needs_revision/uncertain']
        issues = value.get('issues')
        if not isinstance(issues, list) or any(not isinstance(i, dict) or not isinstance(i.get('observation'), str) or i.get('certainty') not in ('confirmed', 'suspected', 'propagated') for i in issues):
            return ['issues needs [{observation, certainty: confirmed/suspected/propagated, evidence_refs?, source_stage?, repair?}]']
        if value.get('status') == 'passed' and issues:
            return ['passed cannot contain unresolved issues']
    else:
        return ['Unknown adaptive role']
    return []


def tool_definitions(role, simple=False):
    if role not in ('solve', 'check'):
        return []
    specs = {
        'request_structure': ('Read the full original table image into fallible HTML and index. Reuse existing valid structure.', {'scope': {'type': 'string'}}, []),
        'request_selection': ('Locate necessary evidence; state an information need, never prescribe a guessed formula. The selector sees the original question.', {'need': {'type': 'string'}}, ['need']),
        'inspect_cells': ('Read values from recognized global 1-based positions, not pixels or coordinate conversion.', {'source_table_id': {'type': 'string'}, 'positions': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}}}}, ['source_table_id', 'positions']),
        'map_coordinates': ('Convert positions using an existing valid extraction. Never read this result as a cell value.', {'extraction_ref': {'type': 'string'}, 'subtable_id': {'type': 'string'}, 'direction': {'type': 'string', 'enum': ['to_source', 'to_subtable']}, 'positions': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}}}, 'output_base': {'type': 'integer', 'enum': [0, 1]}}, ['extraction_ref', 'subtable_id', 'direction', 'positions']),
        'read_evidence': ('Read a bounded page of a current valid evidence artifact.', {'evidence_ref': {'type': 'string'}, 'offset': {'type': 'integer'}, 'max_chars': {'type': 'integer'}}, ['evidence_ref']),
    }
    for name in ('request_structure','request_selection'):
        specs[name][1].update(branch_id={'type':'string'}, issue_id={'type':'string'})
    if simple:
        specs = {'request_supplement': (
            'Execute one authorized branch. The host selects its preassigned role; report the concrete missing evidence.',
            {'branch_id': {'type': 'string'}, 'need': {'type': 'string'}}, ['branch_id', 'need']),
            'read_evidence': specs['read_evidence']}
    return [{'type': 'function', 'function': {'name': name, 'description': desc, 'parameters': {'type': 'object', 'properties': props, 'required': required, 'additionalProperties': False}}} for name, (desc, props, required) in specs.items()]


def response_text(message):
    calls = message.get('tool_calls') or []
    if calls:
        # Preserve IDs, names, raw argument JSON (including duplicates), and text.
        # Individual argument decoding occurs at dispatch, outside format repair.
        return json.dumps({'action': 'tool_batch', 'tool_calls': calls,
                           'assistant_content': message.get('content')}, ensure_ascii=False)
    return message.get('content') or ''


FORMATS = {
    'adaptive_strategy_simple': 'ONE object: roles:[optional understand/select,solve,check], tasks:{role:short task}, reason:short string, experience_ids:{understand:[],select:[],solve:[],check:[],routing:[]}, supplement_conditions:[{id,role,when,task}]. No assessment. No repeated understanding branch if understand is already scheduled.',
    'adaptive_solve_simple': 'ONE object {"answer":<native final payload>,"uncertainties":[]}. answer may be object/list/string/number; never JSON-encode it inside a string. Optional coordinate_requests:[{path:[answer keys/indices],extraction_ref,subtable_id,output_base:0|1}]. Or action:request_supplement/read_evidence with arguments. Do not change values to repair formatting.',
    'adaptive_strategy_initial_planned': 'roles: optional understand/select then solve/check; tasks:role->string; reason:string; assessment:{task_need,structure_risk,localization_risk,coverage,role_benefit}:strings; experience_ids:role/routing->lists; supplement_conditions:[{id,role:understand/select,when,task}] (at most four)',
    'adaptive_understand_supplement': 'observations:[{question:string,finding:string,image_location:string,status:observed/uncertain/contradicts_structure}]; no replacement tables; explicitly state unresolved conventions',
    'adaptive_strategy_initial': 'roles: unique ordered optional understand/select then solve,check; reason:string; tasks:object; assessment:{task_need,structure_risk,localization_risk,coverage,role_benefit}:strings; experience_ids: role/routing -> list of applicable catalog IDs',
    'adaptive_strategy_adjustment': 'roles: unique optional understand/select only ([] allowed); return_to:solve/check; resolve:boolean (true requires return_to solve); optional understanding_mode:supplement/rebuild (rebuild requires understand, blocked structure and available rework); reason:string; tasks:object for optional roles; assessment:{task_need,structure_risk,localization_risk,coverage,role_benefit}:strings; experience_ids: role/routing -> list of IDs',
    'adaptive_strategy': 'roles: ordered unique list ending in solve,check; reason:string; tasks:object mapping every selected role to a task instruction',
    'adaptive_strategy_memory': 'updates:list; [] allowed. Follow the maintenance prompt: add/revise rules contain kind:role/routing, role or roles, condition, do, avoid, limits, evidence_refs; durable rules also need scope:base/conditional and cause. revise needs experience_id. support/retire need experience_id, evidence_refs and observation/reason respectively.',
    'adaptive_understand': 'tables: nonempty [{id:string, html:string}]; optional uncertainties',
    'adaptive_select': 'evidence_mode: original_image/image_region/full_structure/structured_region; scope: text or bounds; image_region REQUIRES bbox:[left,top,right,bottom] normalized 0..1; optional regions and output_requirement',
    'adaptive_solve': 'answer:string; or action: request_structure/request_selection/inspect_cells/map_coordinates/read_evidence with arguments:object',
    'adaptive_check': 'status:passed/needs_revision/uncertain; issues:[{observation:string, certainty:confirmed/suspected/propagated, evidence_refs?:list, source_stage?:string, repair?:string}]; or capability action with arguments',
}


def argument_errors(action, args):
    if not isinstance(action, str) or action not in REQUESTS:
        return ['Unknown capability: ' + str(action)]
    if not isinstance(args, dict):
        return ['arguments must be an object']
    spec = next(t['function']['parameters'] for t in tool_definitions('check') + tool_definitions('check', simple=True) if t['function']['name'] == action)
    errors = ['Missing argument: ' + k for k in spec['required'] if k not in args]
    for key, value in args.items():
        field = spec['properties'].get(key)
        if field is None:
            errors.append('Unknown argument: ' + key)
            continue
        typ = field['type']
        if (typ == 'string' and (not isinstance(value, str) or not value.strip())
                or typ == 'integer' and type(value) is not int
                or typ == 'array' and not isinstance(value, list)):
            errors.append('Invalid type/value for ' + key)
        elif 'enum' in field and value not in field['enum']:
            errors.append('Invalid choice for ' + key)
    if 'positions' in args and isinstance(args['positions'], list):
        if not args['positions'] or any(not isinstance(p, list) or len(p) != 2 or any(type(v) is not int for v in p) for p in args['positions']):
            errors.append('positions requires nonempty integer [row,column] pairs')
    return errors


def decode_call(call, bound_table_id=None):
    from .wire_json import DECODER
    if not isinstance(call, dict) or not isinstance(call.get('function'), dict):
        raise ValueError('Tool call requires a function object')
    function = call['function']
    raw = function.get('arguments')
    if not isinstance(raw, str):
        raise ValueError('Function arguments must be JSON text')
    args = DECODER.decode(raw)
    action = function.get('name')
    if action == 'inspect_cells' and isinstance(args, dict) and 'source_table_id' not in args and bound_table_id:
        args['source_table_id'] = bound_table_id
    problems = argument_errors(action, args)
    if problems:
        raise ValueError('; '.join(problems))
    return {'action': action, 'arguments': args}

FORMATS['adaptive_strategy_fixed'] = 'ONE object: optional_roles:[understand and/or select, or empty], tasks:{role:unresolved task}, reason:string, experience_ids:{role/routing:[]}, supplement_conditions:[{id,role,when,task}]. Host appends solve/check. No source values or answers in assignments.'
FORMATS['adaptive_select_explicit'] = 'ONE selection object. structured_region requires regions:[{source_table_id,row_start,row_end,column_start,column_end}]. All bounds are positive 1-based inclusive endpoints. Disjoint regions are separate objects. No rows/columns arrays.'
FORMATS['adaptive_check_evidence'] = FORMATS['adaptive_check'] + '; checked_facts:[1..6 brief checks actually performed with source positions/labels, or inability to verify]. No long reasoning.'


from .strategy_interface import plan_interface
FORMATS['adaptive_strategy_evidence'] = plan_interface()
