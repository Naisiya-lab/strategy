"""U -> region S -> table tool -> F -> answer C, at most one targeted rework."""
from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
import time
import uuid

from . import transport
from .protocol import VERSION, FORMAT_RETRIES, ProtocolError, decode_with_audit, errors_for
from .adaptive_protocol import response_text
from .providers import profile, build_request
from strategy_runtime.trace_store import TraceStore, trace_enabled
from strategy_runtime.context import select_strategies, fit_request, request_manifest
from strategy_runtime.token_budget import validate_budget


def attachment_context(role, context, image_attached):
    manifest=dict(context.get('evidence_manifest') or {})
    manifest['original_image'] = 'attached_to_this_request' if image_attached else 'not_attached_to_this_request'
    return dict(context,evidence_manifest=manifest)


def output_budget_request(body, cfg, role, client, previous=None):
    """Expand only empty length-limited responses; never change thinking mode."""
    cap = cfg.get('adaptive', {}).get('empty_length_max_tokens')
    if not cap:
        return body
    field = 'max_completion_tokens' if 'max_completion_tokens' in body else 'max_tokens'
    current = body[field]
    preferred = getattr(client, 'state', {}).get('role_output_limits', {}).get(role, current)
    target = max(current, min(cap, preferred))
    if previous:
        choice = previous['raw_response']['choices'][0]
        if choice.get('finish_reason') == 'length' and not response_text(choice['message']).strip():
            used = previous.get('request_max_tokens', current)
            if used >= cap:
                raise ProtocolError(['Empty response at configured output-token ceiling; identical retry suppressed'], role)
            target = min(cap, max(target, used * 2))
    return dict(body, **{field: target})


def payload(role, row, context, cfg, prompt, attach_image=None, interface=None):
    image_attached = transport.uses_image(cfg, role) if attach_image is None else attach_image
    context=attachment_context(role,context,image_attached)
    attachments = context.get('_image_attachments', [])
    visible = {k: v for k, v in context.items() if not k.startswith('_')}
    visible['evidence_manifest'] = dict(visible.get('evidence_manifest', {}), additional_images=[{'evidence_ref': a['evidence_ref'], 'attached': image_attached} for a in attachments])
    if role == 'strategy':
        visible['current_role_output'] = ('Return reusable updates only; an empty list is valid.' if interface == 'adaptive_strategy_memory' else
                                          'Plan the workflow for the quoted task. Select optional roles and justify the plan. Leave answering to solve.')
    elif role == 'solve':
        visible['current_role_output'] = 'Place the requested task payload directly in the role answer field once. Preserve all requested targets and fields.'
    content = json.dumps(visible, ensure_ascii=False)
    if image_attached:
        image = Path(row["image"])
        data = image.read_bytes()
        transport.require(transport.digest(data) == row["image_sha256"], "Prepared image changed")
        mime = mimetypes.guess_type(str(image))[0] or "image/jpeg"
        content = [{"type": "image_url", "image_url": {
            "url": "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")}},
                   {"type": "text", "text": content}]
        for item in attachments:
            extra = Path(item['path']).read_bytes()
            transport.require(transport.digest(extra) == item['sha256'], 'Crop image changed')
            content.insert(-1, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(extra).decode('ascii')}})
    if profile(cfg, role) is not None:
        body = build_request(cfg, role, [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': content}])
        if cfg.get('adaptive', {}).get('native_tools', True) and cfg.get('execution_architecture') in ('selection_first', 'solver_first'):
            from .adaptive_protocol import tool_definitions
            tools = tool_definitions(role) if (role == 'check' or context.get('capability_requests_allowed', False)) and not (context.get('checker_finish_required') or context.get('solver_finish_required')) else []
            if cfg.get('strategy_controller', {}).get('simple_workflow'):
                tools = tool_definitions(role, simple=True) if not (context.get('checker_finish_required') or context.get('solver_finish_required')) else []
                branches = context.get('authorized_supplements', [])
                pages = context.get('readable_pages', [])
                tools = [t for t in tools if (t['function']['name'] == 'request_supplement' and branches
                                              or t['function']['name'] == 'read_evidence' and pages)]
                for tool in tools:
                    props = tool['function']['parameters']['properties']
                    if tool['function']['name'] == 'request_supplement':
                        props['branch_id']['enum'] = [b['id'] for b in branches]
                    else:
                        props['evidence_ref']['enum'] = [p['evidence_ref'] for p in pages]
            elif cfg.get('strategy_controller', {}).get('planned_supplements'):
                completed={b['branch_id'] for b in context.get('investigation_ledger',[])}
                allowed={b['role'] for b in context.get('authorized_supplements',[]) if b['id'] not in completed}
                tools = [t for t in tools if not (
                    t['function']['name']=='inspect_cells' and not context.get('structure_available') or
                    t['function']['name']=='map_coordinates' and not context.get('mapping_available') or
                    t['function']['name']=='request_structure' and ('understand' not in allowed or context.get('current_table_ids')) or
                    t['function']['name']=='request_selection' and 'select' not in allowed)]
                ids = context.get('current_table_ids', [])
                for t in tools:
                    if t['function']['name']=='inspect_cells' and ids:
                        t['function']['parameters']['properties']['source_table_id']['enum']=ids
                        if len(ids)==1:
                            t['function']['parameters']['required'].remove('source_table_id')
                            t['function']['description'] += ' The host binds the sole current table automatically; omit source_table_id.'
            if tools:
                body.update(tools=tools, tool_choice='auto', parallel_tool_calls=False, stream=False)
        return body
    body = {"model": cfg["models"][role], "stream": cfg.get("stream", True),
            "max_tokens": cfg["max_tokens"][role],
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": content}]}
    if role in ("select", "solve") and not transport.uses_image(cfg, role):
        body.update(transport.text_api(cfg, role)["request_options"])
        if body["stream"]:
            body["stream_options"] = {"include_usage": True}
    else:
        body["thinking"] = {"type": cfg["thinking"]}
        body["reasoning_effort"] = cfg["reasoning_effort"][role]
    return body


def _format_request(body, role, prompt, previous_text, errors, original_task=None, plan_mode=None):
    if plan_mode == 'json_examples' and role == 'adaptive_strategy_evidence':
        repair = dict(instruction='Return the complete strategy plan in the assigned format. The original task is for solve. Preserve any valid decisions.',
                      previous_output=previous_text, interface_error='; '.join(errors))
        return dict(body, messages=[dict(body['messages'][0], content=prompt), body['messages'][1],
                                    dict(role='user', content=json.dumps(repair, ensure_ascii=False))])
    if not previous_text.strip():
        # Nothing exists to repair. Reuse the grounded request within the same
        # retry allowance; fit_request still checks context/image budgets.
        return dict(body, messages=[dict(m, content=prompt) if i == 0 else dict(m)
                                    for i, m in enumerate(body['messages'])])
    # Repair representation only, on the same model. Do not resend an image or
    # the complete upstream history to fix duplicated keys/JSON punctuation.
    fields = {
        "understand": "tables: [{id: string, html: string}]",
        "select": "action: extract, targets: string[], evidence_requirements: string[], answer_requirements: string[], regions: [{id, source_table_id, rows: [first,last], columns: [first,last]}]; all five fields at the SAME level. Or action: inspect, queries: [{source_table_id, positions}]",
        "solve": "answer: string; optional coordinate_requests for program conversion",
        "check": "action: judge, status: string, issues: list; or action: inspect, queries: list",
        "select_direct": "targets: string[], evidence_requirements: string[], answer_requirements: string[], source_table_ids: [existing source table IDs]; all four fields at the SAME level; never copy HTML",
        "solve_direct": "answer: string containing the final response and literal final coordinates; status and review_request",
        "check_final": "action: judge, status: string, issues: list",
        "understand_final": "tables: [{id: string, html: string}]",
    }
    fields['select_regions'] = 'action: extract, regions: [{id, source_table_id, rows: [first,last], columns: [first,last]}]; or action: inspect, queries: [{source_table_id, positions}]'
    fields['select_direct_regions'] = 'source_table_ids: [existing source table IDs]; never copy HTML'
    from .adaptive_protocol import FORMATS
    fields.update(FORMATS)
    repair = {"previous_output": previous_text, "interface_errors": errors,
              "required_interface": fields[role],
              "instruction": "Correct only the JSON representation and required interface fields. Preserve the existing table text, numbers, region decisions and answer. Do not invent missing content."}
    if plan_mode and role in ('adaptive_strategy_evidence','adaptive_check_evidence'):
        repair['required_interface'] = 'Use the system format above.'
        repair['instruction'] = 'Return the complete corrected response. Keep unambiguous decisions unchanged; correct only the reported errors.'
    if role in ("select", "select_direct", "adaptive_select") and original_task is not None:
        repair["task"] = original_task
        repair["instruction"] += " Derive missing requirements only from this original task; do not invent table observations or a calculation plan."
    if role.startswith('adaptive_'):
        # Ground semantic field recovery in the same original image/task/evidence.
        messages = [dict(m, content=prompt) if i == 0 else dict(m)
                    for i, m in enumerate(body['messages'])]
        messages.append({'role': 'user', 'content': json.dumps(repair, ensure_ascii=False)})
        return dict(body, messages=messages)
    return dict(body, messages=[{"role": "system", "content": prompt},
                                {"role": "user", "content": json.dumps(repair, ensure_ascii=False)}])


def invoke(role, stage, row, context, cfg, prompt, client, sample_dir, log_path, *, interface=None, attach_image=None):
    interface = interface or role
    context=attachment_context(role,context,transport.uses_image(cfg,role) if attach_image is None else attach_image)
    evidence = TraceStore(sample_dir) if trace_enabled(cfg) else None
    path = sample_dir / (stage + ".json")
    retry_plan = cfg.get("_tool_retry_plan")
    if retry_plan and role==retry_plan["owner"] and stage.startswith(f"r{retry_plan.get('content_reworks_used', 0):02d}_") and "_tool_repair_" not in stage and "_after_read_" not in stage:
        context=dict(context,tool_retry_context={"id":retry_plan["id"],"previous_output":retry_plan["previous_output"],
            "tool_errors":retry_plan["tool_errors"],"previous_table_version":retry_plan["previous_table_version"]})
    strategies, strategy_report = select_strategies(cfg, role, context, protocol=VERSION, interface=interface)
    limit = cfg.get('context', {}).get('max_text_utf8_bytes', {}).get(role)
    if cfg.get('execution_architecture') in ('selection_first', 'solver_first'):
        adaptive_limit = cfg['adaptive']['max_context_bytes']
        limit = min(limit, adaptive_limit) if limit is not None else adaptive_limit
    token_budget = validate_budget(cfg, role)
    base_prompt = prompt
    # The persistent per-sample ledger remembers an observed output shortage.
    # Pass the adjusted body through fit_request so context accounting includes it.
    original_payload = lambda p: output_budget_request(payload(role,row,context,cfg,p,attach_image,interface), cfg, role, client)
    body, prompt, manifest = fit_request(original_payload,
                                        prompt, strategies, strategy_report, limit, token_budget=token_budget)
    strategy_report = manifest['strategy']
    active_strategies = [item for item in strategies if item['version'] in strategy_report['injected']]
    if manifest['budget_status'] in ('source_exceeds_limit', 'measurement_unavailable'):
        if evidence:
            evidence.record('context_budget_rejected', stage, role,
                            {'request_ref': evidence.save_request(body), 'context_manifest': manifest})
        raise ProtocolError(['Required source context cannot satisfy configured context budget; no source facts were removed'],role,stage)
    fingerprint = transport.semantic_request_fingerprint(body)
    record = transport.read_json(path) if path.exists() else None
    shared = cfg.get("initial_understanding_cache")
    if record is None and shared and role == "understand" and stage == "r00_01_understand":
        source = Path(shared)/"samples"/row["id"]/(stage+".json")
        transport.require(source.is_file(), "Shared understanding is not ready")
        reused = transport.read_json(source)
        transport.require(reused["base_request_fingerprint"] == fingerprint and reused["protocol"]["version"] == VERSION
                          and reused["protocol"]["status"] == "accepted"
                          and reused["endpoint"] == transport.api_binding(cfg, role)[0], "Shared understanding does not match this request")
        record = dict(reused, seconds=0.0, time=transport.stamp(),
                      reused_from={"path": str(source.resolve()), "sha256": transport.digest(source.read_bytes()),
                                   "source_seconds": reused["seconds"], "source_attempt_id": reused["attempt_id"]})
        transport.save_json(path, record)

    def persist():
        transport.save_json(sample_dir / "attempts" / (stage + "_" + record["attempt_id"] + ".json"), record)
        transport.save_json(path, record)
        if evidence:
            evidence.attempt(record)

    if record is not None:
        if record.get("reused_from"):
            origin = record["reused_from"]
            transport.require(Path(origin["path"]).is_file() and transport.digest(Path(origin["path"]).read_bytes()) == origin["sha256"],
                              "Shared understanding changed after reuse; use a new run")
        transport.require(record["protocol"]["version"] == VERSION, "Cached protocol changed; use a new run")
        transport.require(record["endpoint"] == transport.api_binding(cfg, role)[0], "Cached endpoint changed")
        if record["base_request_fingerprint"] != fingerprint:
            # Frozen config/prompt/source checks happen before the sample runs.
            # A changed upstream/tool-feedback message needs a fresh request,
            # not a fatal cache gate or reuse of an unrelated response.
            transport.log(log_path, f"{row['id']} {stage} input changed; prior response remains in attempts")
            record = None
        if record is not None and record["protocol"]["status"] == "accepted":
            transport.log(log_path, f"{row['id']} {stage} resume cached")
            return record["output"]
        if record is not None and record["protocol"]["status"] == "transport_failed":
            record = None
        elif record is not None and record["protocol"]["status"] == "exhausted":
            if not cfg.get("_retry_protocol_errors"):
                raise ProtocolError(record["protocol"]["errors"], role, stage)
            record = None

    max_repairs = cfg.get("communication", {}).get("format_retries", FORMAT_RETRIES)
    while True:
        if record is None or record["protocol"]["status"] == "retry_pending":
            previous = record
            repair_index = 0 if previous is None else previous["protocol"]["format_retry_index"] + 1
            if previous is None:
                request = body
                strategy_baseline = dict(request, messages=[dict(message, content=base_prompt) if i == 0 else message
                                          for i, message in enumerate(request['messages'])]) if token_budget and 'max_strategy_tokens' in token_budget else None
                actual_manifest = request_manifest(request, strategy_report=strategy_report, token_budget=token_budget,
                                                   strategy_baseline=strategy_baseline)
            else:
                request, prompt, actual_manifest = fit_request(
                    lambda p: _format_request(output_budget_request(body, cfg, role, client, previous), interface, p,
                        (response_text(previous['raw_response']['choices'][0]['message']) if interface.startswith('adaptive_') else previous['raw_response']['choices'][0]['message'].get('content') or ''),
                        previous['protocol']['errors'], context.get('task'), cfg.get('tabflash_plan_format')), base_prompt, active_strategies, strategy_report,
                    limit, token_budget=token_budget)
                strategy_report = actual_manifest['strategy']
                active_strategies = [item for item in active_strategies if item['version'] in strategy_report['injected']]
            actual_manifest.update(text_budget_utf8_bytes=limit,
                                   budget_status='within_limit' if limit or token_budget else 'not_configured')
            token_status = actual_manifest.get('token_measurement', {}).get('status', 'within_limit')
            strategy_status = actual_manifest['strategy'].get('token_budget', {}).get('status', 'within_limit')
            if (limit is not None and actual_manifest['text_utf8_bytes'] > limit) or token_status != 'within_limit' or strategy_status != 'within_limit':
                actual_manifest['budget_status'] = 'measurement_unavailable' if token_status.startswith('unmeasured') or strategy_status.startswith('unmeasured') else 'source_exceeds_limit'
                if evidence:
                    evidence.record('context_budget_rejected', stage, role,
                        {'request_ref': evidence.save_request(request), 'context_manifest': actual_manifest,
                         'format_retry_index': repair_index})
                raise ProtocolError(['Format repair context cannot satisfy configured context budget; original response retained'],role,stage)
            transport.log(log_path, f"{row['id']} {stage} requesting format_retry={repair_index}")
            started = time.monotonic()
            failure = None
            attempt_id = uuid.uuid4().hex
            request_ref, request_event = None, None
            if evidence:
                request_ref = evidence.save_request(request)
                parent = evidence.latest()
                request_event = evidence.record("model_request", stage, role,
                    {"request_ref": request_ref, "format_retry_index": repair_index,
                     "context_manifest": actual_manifest,
                     "interface": interface, "parent_attempt_id": previous["attempt_id"] if previous else None},
                    logical_id=attempt_id, parents=[parent] if parent else [])
            try:
                raw = client.call(request, row["id"], stage, role=role)
            except transport.ApiFailure as exc:
                failure = exc
                raw = {"api_error": {"message": str(exc), "http_status": exc.http_status,
                                     "retryable": exc.retryable, "fatal": exc.fatal}}
            images = sum(1 for m in request["messages"] if isinstance(m.get("content"), list)
                         for item in m["content"] if item.get("type") == "image_url")
            from .request_evidence import describe
            sent_evidence = describe(request, row, context)
            record = {"role": role, "stage": stage, "time": transport.stamp(), "attempt_id": attempt_id,
                      "parent_attempt_id": previous["attempt_id"] if previous else None,
                      "tool_retry_id": retry_plan["id"] if retry_plan else None,
                      "base_request_fingerprint": fingerprint,
                      "request_fingerprint": raw.get("_transport", {}).get("effective_request_fingerprint", transport.semantic_request_fingerprint(request)), "input": context,
                      "image_attached": bool(images), "image_count": images, "interface": interface,
                      "request_evidence": sent_evidence,
                      "model": cfg["models"][role], "endpoint": transport.api_binding(cfg, role)[0],
                      "request_options": profile(cfg, role).get("request_options", {}) if profile(cfg, role) is not None else {},
                      "requested_max_tokens": request.get("max_completion_tokens", request.get("max_tokens")),
                      "request_max_tokens": raw.get("_transport", {}).get("effective_max_tokens", request.get("max_completion_tokens", request.get("max_tokens"))),
                      "request_reasoning_effort": request.get("reasoning_effort"),
                      "seconds": round(time.monotonic()-started, 3), "raw_response": raw, "output": None,
                      "protocol": {"version": VERSION, "status": "transport_failed" if failure else "pending",
                                   "format_retry_index": repair_index, "errors": [str(failure)] if failure else []}}
            if evidence:
                record.update(request_ref=request_ref, input_event_ids=[request_event])
                wire_event = raw.get("_transport", {}).get("response_event_id")
                if wire_event:
                    record["input_event_ids"].append(wire_event)
            persist()
            if failure:
                failure.role, failure.stage = role, stage
                raise failure
        try:
            choice = record["raw_response"]["choices"][0]
            # A length-truncated response is accepted when its interface can be
            # read. Preserve finish_reason; do not equate truncation with failure.
            text = response_text(choice["message"]) if interface.startswith("adaptive_") else choice["message"].get("content")
            if cfg.get('tabflash_plan_format'):
                from .tabflash_formats import decode
                prior_text = None
                if cfg['tabflash_plan_format'] == 'tagged' and interface == 'adaptive_strategy_evidence' and record.get('parent_attempt_id'):
                    prior_path = sample_dir / 'attempts' / (stage + '_' + record['parent_attempt_id'] + '.json')
                    prior_text = response_text(transport.read_json(prior_path)['raw_response']['choices'][0]['message'])
                output, representation_repairs = decode(text, interface, cfg['tabflash_plan_format'], decode_with_audit, prior_text)
            else:
                output, representation_repairs = decode_with_audit(text, interface)
        except ProtocolError as exc:
            record["protocol"]["errors"] = exc.errors
            exhausted = record["protocol"]["format_retry_index"] >= max_repairs
            record["protocol"]["status"] = "exhausted" if exhausted else "retry_pending"
            persist()
            if exhausted:
                raise ProtocolError(exc.errors, role, stage) from exc
            continue
        record["output"] = output
        record["protocol"].update(status="accepted", errors=[], representation_repairs=representation_repairs)
        persist()
        transport.log(log_path, f"{row['id']} {stage} saved seconds={record['seconds']}")
        return output
