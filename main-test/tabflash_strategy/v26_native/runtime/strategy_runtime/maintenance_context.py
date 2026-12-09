"""Separate total-request and historical-evidence budgets for batch maintenance."""
from .storage import canonical, digest
from .token_budget import measure_request


def build_context_request(build_request, cfg, prompt, context):
    from .maintenance_tools import enabled, definitions, exchange_messages
    from tool_loop_runtime.transport import uses_image
    visible = {k: v for k, v in context.items() if not k.startswith('_')}
    # Host capabilities, not assumptions inferred from a model name or one trace.
    # Keep them in every request and its baseline, including submit-only requests.
    visible['execution_role_capabilities'] = {
        role: {'original_image_access': uses_image(cfg, role),
               'experience_enabled': role != 'understand'}
        for role in ('understand', 'select', 'solve', 'check')}
    native = enabled(cfg)
    exchange = exchange_messages(context) if native else []
    if exchange:
        visible.pop('read_results', None)
    messages = [{'role': 'system', 'content': prompt},
                {'role': 'user', 'content': canonical(visible).decode('utf-8')}]+exchange
    request = build_request(cfg, 'solve', messages)
    if native:
        request.update(tools=definitions(context.get('phase') == 'submit_only'),
                       tool_choice='auto', stream=False)
    return request


def measure_context(build_request, cfg, prompt, context, spec, request=None):
    request = request if request is not None else build_context_request(build_request, cfg, prompt, context)
    baseline = build_context_request(build_request, cfg, prompt, dict(context, cases=[], read_results=[]))
    measured = measure_request(request, spec)
    base = measure_request(baseline, spec)
    delta = measured['input_tokens'] - base['input_tokens'] if measured['input_tokens'] is not None and base['input_tokens'] is not None else None
    used = max(0, delta) if delta is not None else None
    limit = spec['max_evidence_tokens']
    return {'request': measured, 'evidence': {'limit': limit, 'incremental_input_tokens': used,
        'signed_delta': delta, 'baseline_input_tokens': base['input_tokens'],
        'baseline_request_sha256': digest(baseline), 'scope': ['cases', 'read_results'],
        'status': 'unmeasured_evidence_baseline' if used is None else 'source_exceeds_limit' if used > limit else 'within_limit'},
        'truncated_source': False}


def rejection(measured):
    statuses = (measured['request']['status'], measured['evidence']['status'])
    if any(s.startswith('unmeasured') for s in statuses):
        return 'token_measurement_unavailable'
    if statuses[0] != 'within_limit':
        return 'context_token_budget_exhausted'
    if statuses[1] != 'within_limit':
        return 'evidence_token_budget_exhausted'
    return None
