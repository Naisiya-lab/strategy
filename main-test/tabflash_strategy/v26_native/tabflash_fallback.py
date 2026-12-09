"""Opt-in, process-local TabFlash adaptations. The bundled v26 files stay pristine."""
from contextlib import contextmanager
from unittest.mock import patch
import json
from tool_loop_runtime import stages, transport
from tool_loop_runtime.protocol import ProtocolError
from tool_loop_runtime.strategy_controller import StrategyTask

REVISION = 'checker_delivery_v1'

def escape_controls(text):
    out = []
    quoted = escaped = False
    for ch in text:
        if quoted and not escaped and ch in '\r\n\t':
            out.append(json.dumps(ch)[1:-1])
            continue
        out.append(ch)
        if escaped:
            escaped = False
        elif quoted and ch == '\\':
            escaped = True
        elif ch == '"':
            quoted = not quoted
    return ''.join(out)

def decode(original, text, interface):
    try:
        return original(text, interface)
    except ProtocolError:
        if not interface.startswith('adaptive_understand') or not isinstance(text, str):
            raise
        repaired = escape_controls(text)
        if repaired == text:
            raise
        output, audit = original(repaired, interface)
        return output, ['escaped_literal_string_controls', *audit]

def run_task(original, task):
    path = task.folder / 'result.json'
    if task.state['phase'] == 'finished' and path.exists():
        previous = transport.read_json(path)
        if previous.get('termination_reason') == 'checker_format_exhausted':
            return previous
    try:
        return original(task)
    except ProtocolError as exc:
        active = task.state.get('active_call', {})
        ref = task.state.get('candidate_ref')
        candidate = task.state.get('candidate') or {}
        if (exc.role != 'check' or not exc.stage or task.state['phase'] != 'check'
                or active != {'role': 'check', 'stage': exc.stage} or not ref
                or not str(candidate.get('answer') or '').strip()):
            raise
        attempt = task.folder / (exc.stage + '.json')
        if not attempt.exists():
            raise
        protocol = transport.read_json(attempt).get('protocol', {})
        if protocol.get('status') != 'exhausted' or protocol.get('errors') != exc.errors:
            raise
        try:
            task.ev.get(ref)
        except (KeyError, ValueError):
            raise exc
        _, validation = task.validate(candidate)
        if validation['delivery']['errors']:
            raise
        event = dict(stage=exc.stage, errors=exc.errors, candidate_ref=ref,
                     format_retry_index=protocol.get('format_retry_index'), revision=REVISION)
        task.state['history'].append({'tabflash_checker_fallback': event})
        task.record('tabflash_checker_fallback', event, exc.stage)
        # finish persists the result and state. Never enter strategy maintenance.
        cfg = task.cfg
        task.cfg = dict(cfg, strategy_controller=dict(cfg['strategy_controller'], maintain=False))
        try:
            return task.finish('checker_format_exhausted', 'unverified')
        finally:
            task.cfg = cfg

@contextmanager
def enabled():
    reader, run = stages.decode_with_audit, StrategyTask.run
    with patch.object(stages, 'decode_with_audit', lambda t, i: decode(reader, t, i)), \
         patch.object(StrategyTask, 'run', lambda task: run_task(run, task)):
        yield
