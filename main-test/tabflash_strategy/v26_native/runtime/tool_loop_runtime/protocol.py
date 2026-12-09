"""Minimal executable message interfaces, without task-correctness judgments."""
import re
from .wire_json import DECODER, _object_spans, ProtocolError

VERSION = "adaptive_selection_first_v3"
FORMAT_RETRIES = 2


def errors_for(role, obj):
    if role.startswith("adaptive_"):
        from .adaptive_protocol import errors
        return errors(role, obj)
    errors = []
    region_only = role in ('select_regions','select_direct_regions')
    if region_only:role = role.removesuffix('_regions')
    def field(value, key, typ):
        item = value.get(key) if isinstance(value, dict) else None
        if type(item) is not typ:
            errors.append(key + " must be " + typ.__name__)
            return None
        return item
    if not isinstance(obj, dict):
        return ["Return one JSON object"]
    if role in ("understand", "select", "solve", "check") and obj.get("action") == "view_image":
        return []
    if role == 'check' and obj.get('action') == 'read_table':
        return [] if isinstance(obj.get('source_table_id'), str) else ['read_table needs source_table_id']
    if role == "select_direct":
        if not region_only:task_spec_errors(obj, errors)
        if 'source_table_ids' in obj:
            ids=field(obj,'source_table_ids',list)
            if not ids or any(not isinstance(v,str) or not v for v in ids) or len(set(ids))!=len(ids):
                errors.append('source_table_ids requires unique existing table IDs')
            if 'subtables' in obj:errors.append('Choose source_table_ids or subtables, not both')
            return errors
        for table in field(obj, "subtables", list) or []:
            for key in ("id", "source_table_id", "html"):
                field(table, key, str)
            for key in ("source_rows", "source_columns"):
                field(table, key, list)
        return errors
    if role == "solve_direct":
        field(obj, "answer", str)
        if obj.get("coordinate_requests") or "{{coord:" in str(obj.get("answer", "")):
            errors.append("Write final coordinates directly in answer")
        return errors
    if role in ("check_final", "understand_final"):
        if obj.get("action") in ("inspect", "view_image"):
            return ["Return the final judgment" if role == "check_final" else "Return the HTML tables"]
        role = role.split("_")[0]
    if role == "understand":
        for table in field(obj, "tables", list) or []:
            field(table, "id", str)
            field(table, "html", str)
    elif role in ("select", "check"):
        action = field(obj, "action", str)
        if action == "inspect":
            query_errors(obj, errors)
        elif role == "select" and action == "extract":
            if not region_only:task_spec_errors(obj, errors)
            for region in field(obj, "regions", list) or []:
                field(region, "id", str)
                field(region, "source_table_id", str)
                for name in ("rows", "columns"):
                    pair = field(region, name, list)
                    if pair is not None and (len(pair) != 2 or any(type(v) is not int for v in pair)):
                        errors.append(name + " needs [first,last] integers for extraction")
        elif role == "check" and action == "judge":
            field(obj, "status", str)
            issues = field(obj, "issues", list)
            if issues is not None and any(not isinstance(i, dict) for i in issues):
                errors.append("issues must contain objects")
            # No status/issue consistency rules or required explanatory prose.
        elif action is not None:
            errors.append("action must be inspect or " + ("extract" if role == "select" else "judge"))
    elif role == "solve":
        field(obj, "answer", str)
        # Optional coordinate requests are handled by the requested tool, not a
        # pre-handoff answer gate. Direct coordinates/text are valid messages.
    else:
        raise ValueError("Unknown role " + role)
    return errors


def task_spec_errors(obj, errors):
    """Validate representation only; never classify the question or judge its meaning."""
    fields = ("targets", "evidence_requirements", "answer_requirements")
    spec = obj.get("task_spec") if 'task_spec' in obj else {k:obj[k] for k in fields if k in obj}
    if not isinstance(spec, dict) or not set(fields) <= set(spec):
        errors.append("task_spec requires targets, evidence_requirements, answer_requirements")
        return
    for name in fields:
        value = spec[name]
        if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
            errors.append("task_spec." + name + " must be a list of nonempty strings")
        elif name != "targets" and not value:
            errors.append("task_spec." + name + " must state the needed requirements")


def query_errors(obj, errors):
    queries = obj.get("queries")
    if not isinstance(queries, list):
        errors.append("inspect requires a queries list")
        return
    for query in queries:
        if not isinstance(query, dict) or not isinstance(query.get("source_table_id"), str):
            errors.append("Each query needs source_table_id")
            continue
        positions = query.get("positions")
        if not isinstance(positions, list) or any(not isinstance(p, list) or len(p) != 2 or any(type(v) is not int for v in p) for p in positions):
            errors.append("Query positions must contain [row,column] integers")


def selection_shape(value):
    """Canonical internal shape; accepted legacy layouts never change field values."""
    if not isinstance(value, dict):
        return value, []
    value = dict(value)
    fields = ('targets', 'evidence_requirements', 'answer_requirements')
    changes = []
    for key in ('task_summary', 'task_type', 'operation'):
        if key in value:
            value.pop(key)
            changes.append('ignore_unused_'+key)
    spec = value.get('task_spec')
    if isinstance(spec, dict):
        spec = dict(spec)
        for key in ('regions', 'subtables'):
            if key in spec:
                if key in value and value[key] != spec[key]:
                    raise ProtocolError(['Conflicting nested and top-level '+key], 'select')
                value[key] = spec.pop(key)
                changes.append('lift_nested_'+key)
        extras = set(spec) - set(fields)
        for key in sorted(extras):
            spec.pop(key)
            changes.append('ignore_unused_spec_'+key)
        value['task_spec'] = spec
    flat = {k:value[k] for k in fields if k in value}
    if flat:
        if spec is not None and flat != spec:
            raise ProtocolError(['Conflicting flat and nested requirements'], 'select')
        value['task_spec'] = flat
        for k in flat: del value[k]
        changes.append('flat_to_internal_spec')
    return value, changes


def decode_with_audit(text, role):
    if not isinstance(text, str) or not text.strip():
        raise ProtocolError(["Empty response content"], role)
    stripped = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.S | re.I)
    if fence:
        stripped = fence.group(1)
    repairs = []
    try:
        value = DECODER.decode(stripped)
    except ValueError as original:
        # Only one missing object-closing brace at a known sibling boundary.
        # Parse complete candidates with the duplicate-key rejecting decoder.
        candidates = []
        if role in ('select', 'select_direct'):
            for match in re.finditer(r',\s*"(?:regions|subtables)"\s*:', stripped):
                repaired = stripped[:match.start()] + '}' + stripped[match.start():]
                try:
                    possible, changes = selection_shape(DECODER.decode(repaired))
                    if not errors_for(role, possible): candidates.append((possible, changes))
                except (ValueError, ProtocolError):
                    pass
        if len(candidates) == 1:
            value, changes = candidates[0]
            return value, ['insert_missing_spec_closing_brace'] + changes
        spans = list(_object_spans(stripped))
        if role == 'adaptive_check' and len(spans) > 1:
            # Explanations may quote candidate answers. Select only a unique
            # top-level review object; never choose among conflicting reviews.
            reviews = []
            try:
                for start, end in spans:
                    candidate = DECODER.decode(stripped[start:end])
                    if isinstance(candidate, dict) and set(candidate) & {'status', 'issues', 'action'}:
                        reviews.append((candidate, start, end))
            except ValueError as exc:
                raise ProtocolError(['Malformed JSON fragment: ' + str(exc)], role) from exc
            if len(reviews) != 1:
                raise ProtocolError(['Ambiguous review objects; provide one judgment'], role)
            value, start, end = reviews[0]
            problems = errors_for(role, value)
            if problems:
                raise ProtocolError(problems, role)
            return value, [{'kind': 'unique_review_in_explanation', 'start': start, 'end': end,
                            'other_json_objects': len(spans) - 1}]
        if len(spans) != 1:
            raise ProtocolError(["JSON cannot be read: " + str(original)], role) from original
        start, end = spans[0]
        try:
            value = DECODER.decode(stripped[start:end])
        except ValueError as exc:
            raise ProtocolError(["JSON cannot be read: " + str(exc)], role) from exc
    if role in ('select', 'select_direct'):
        value, repairs = selection_shape(value)
    if role.startswith('adaptive_') and isinstance(value, dict) and not set(value) & {'action', 'answer', 'tables', 'evidence_mode', 'status'}:
        wrappers = [value[k] for k in ('result', 'output', 'data') if isinstance(value.get(k), dict)]
        if len(wrappers) == 1:
            value = wrappers[0]
            repairs.append('unwrap_unique_adaptive_result')
        elif len(wrappers) > 1:
            raise ProtocolError(['Ambiguous response wrappers; preserve one unambiguous result'], role)
    if role == 'adaptive_strategy_memory' and isinstance(value, dict):
        for entry in value.get('updates', []) if isinstance(value.get('updates'), list) else []:
            if isinstance(entry, dict) and entry.get('kind') in ('understand','select','solve','check') and entry.get('role') == entry['kind']:
                entry['kind'] = 'role'
                repairs.append('normalize_matching_role_kind')
    if role in ('adaptive_strategy_initial', 'adaptive_strategy_adjustment', 'adaptive_strategy_initial_planned') and isinstance(value, dict):
        tasks = value.get('tasks')
        if isinstance(tasks, dict):
            for name, task in tasks.items():
                if isinstance(task, list) and task and all(isinstance(t, str) and t.strip() for t in task):
                    tasks[name] = '\n'.join(task)
                    repairs.append('join_task_steps_preserving_order')
        assessment = value.get('assessment')
        nested = assessment.get('reason') if isinstance(assessment, dict) else None
        if isinstance(nested, str) and nested.strip():
            if 'reason' not in value:
                value = dict(value, reason=nested)
                repairs.append('promote_assessment_reason')
            elif value['reason'] != nested:
                raise ProtocolError(['Conflicting top-level reason and assessment.reason; provide one explanation'], role)
    if role == 'adaptive_strategy_evidence':
        from .evidence_contract import validate_plan
        validate_plan(value)
        from .explicit_workflow import normalize
        value, changes = normalize(value, 'adaptive_strategy_fixed')
        repairs.extend(changes)
    if role in ('adaptive_strategy_fixed', 'adaptive_select_explicit'):
        from .explicit_workflow import normalize
        value, changes = normalize(value, role)
        repairs.extend(changes)
    if role == 'adaptive_strategy_simple':
        from .simple_workflow import normalize_plan
        value, changes = normalize_plan(value)
        repairs.extend(changes)
    errors = errors_for(role, value)
    if errors:
        raise ProtocolError(errors, role)
    return value, repairs


def decode(text, role):
    return decode_with_audit(text, role)[0]
