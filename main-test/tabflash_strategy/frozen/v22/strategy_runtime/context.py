"""Role-local strategy retrieval and explicit, non-destructive context accounting."""
from __future__ import annotations

from copy import deepcopy
import re
import sqlite3
from contextlib import closing

from .storage import canonical, digest


def has_field(value, path):
    def walk(value, parts):
        if not parts:return value is not None
        part,*rest=parts
        if isinstance(value,list):
            if part=='*':return bool(value) and all(walk(item,rest) for item in value)
            return part.isdecimal() and int(part)<len(value) and walk(value[int(part)],rest)
        return isinstance(value,dict) and part in value and walk(value[part],rest)
    return walk(value,path.split('.'))


GENERIC_TRIGGERS = {'cell_list', 'list', 'table', 'answer', 'row', 'column', 'row_id', 'column_id', 'axis_bounds'}

GUIDANCE_PREFIX = ('\n\nOptional experience: use only when its condition and required evidence match the original '
                   'question and current facts. Otherwise ignore it. Preserve source facts and the output interface.\n')


def select_strategies(cfg, role, context, *, protocol, interface=None):
    options = cfg.get('strategy', {})
    if role == 'understand':
        return [], {'enabled': False, 'recalled': [], 'injected': [], 'reason': 'fixed_image_transcription'}
    if not options.get('enabled', False):
        return [], {'enabled': False, 'recalled': [], 'injected': []}
    bundle = options.get('bundle')
    if not bundle or digest(bundle['snapshot']) != bundle['snapshot_id']:
        raise ValueError('Strategy loading requires a valid frozen snapshot')
    if set(bundle['entries']) != set(bundle['snapshot']['versions']):
        raise ValueError('Frozen strategy entries changed')
    from .learning_views import intent_text
    from .stage_facts import stage_facts, recognized_axis_evidence
    intent = intent_text(context)
    facts = stage_facts(context)
    structural_evidence = recognized_axis_evidence(context) if options.get('recognized_axis_recall', False) else []
    facts = sorted(set(facts + [e['fact'] for e in structural_evidence]))
    query = intent + ' ' + ' '.join(facts)
    eligible, decisions = [], []
    for version, entry in sorted(bundle['entries'].items()):
        if digest(entry) != version:
            raise ValueError('Frozen strategy content changed')
        reason = None
        compatibility = entry['compatibility']
        if role not in entry['target_roles']:
            reason = 'role_mismatch'
        elif entry.get('origin')=='maintenance_candidate' and len(entry['target_roles'])>1 and role in ('select','check') and role not in entry.get('role_lessons',{}):
            reason = 'missing_role_procedure'
        elif compatibility['protocol'] != protocol or cfg['models'][role] not in compatibility['models']:
            reason = 'incompatible'
        elif 'interfaces' in compatibility and (interface or role) not in compatibility['interfaces']:
            reason = 'incompatible_interface'
        elif entry['task_types']:
            # Historical label-scoped versions need explicit semantic migration;
            # do not silently broaden their scope or read benchmark labels.
            reason = 'legacy_task_scope_requires_migration'
        elif any(not has_field(context, field) for field in entry['required_inputs']):
            reason = 'missing_inputs'
        elif any(term.lower() in intent for term in entry['exclusion_terms']):
            reason = 'excluded'
        elif not any(term.lower() in query for term in entry['trigger_terms'] if term.lower().strip() not in GENERIC_TRIGGERS):
            reason = 'trigger_not_matched'
        decision = {'version': version, 'strategy_id': entry['strategy_id'], 'reason': reason}
        decisions.append(decision)
        if reason is None:
            eligible.append((version, entry, decision))
    # Only filtered candidates enter full-text ranking. No vector service or mutable index is needed.
    ranks = {}
    terms = list(dict.fromkeys(re.findall(r'\w+', query)))[:100]
    if eligible and terms:
        with closing(sqlite3.connect(':memory:')) as db:
            db.execute('CREATE VIRTUAL TABLE candidate USING fts5(version UNINDEXED, text)')
            for version, entry, _ in eligible:
                db.execute('INSERT INTO candidate VALUES (?,?)',
                           (version, ' '.join([entry['title'], *entry['experience'].values(), *entry.get('role_lessons',{}).values()])))
            expression = ' OR '.join('"'+term.replace('"', '""')+'"' for term in terms)
            ranks = dict(db.execute('SELECT version,bm25(candidate) FROM candidate WHERE candidate MATCH ?', (expression,)))
    eligible.sort(key=lambda row: (ranks.get(row[0], 0.0), row[0]))
    chosen, chosen_ids, blocked, used = [], set(), set(), 0
    for version, entry, decision in eligible:
        guidance = {'strategy_id': entry['strategy_id'], 'version': version,
                    'cue': entry['experience']['cue'], 'procedure': entry.get('role_lessons',{}).get(role,entry['experience']['lesson'])}
        size = len(GUIDANCE_PREFIX.encode('utf-8')) + len(canonical(chosen+[guidance]))
        if entry['strategy_id'] in blocked or set(entry['conflicts']) & chosen_ids:
            decision['reason'] = 'conflict'
        elif len(chosen) >= options['max_items']:
            decision['reason'] = 'item_budget'
        elif size > options['max_utf8_bytes']:
            decision['reason'] = 'strategy_budget'
        else:
            chosen.append(guidance)
            chosen_ids.add(entry['strategy_id'])
            blocked.update(entry['conflicts'])
            used = size
            decision['reason'] = 'injected'
    return chosen, {'enabled': True, 'snapshot_id': bundle['snapshot_id'], 'mode': options['mode'],
                    'retrieval_facts': facts,
                    'retrieval_evidence': structural_evidence,
                    'recalled': decisions, 'injected': [s['version'] for s in chosen],
                    'guidance_utf8_bytes': used, 'budget_unit': 'utf8_bytes_not_model_tokens'}


def augment_prompt(prompt, strategies):
    if not strategies:
        return prompt
    return prompt + GUIDANCE_PREFIX + canonical(strategies).decode('utf-8')


def fit_request(build, prompt, strategies, report, limit=None, *, token_budget=None):
    """Fit optional guidance only. Never truncate task/table facts to fit a budget."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Context text limit must be a positive UTF-8 byte count')
    strategies, report = deepcopy(strategies), deepcopy(report)
    baseline = build(prompt) if token_budget is not None and 'max_strategy_tokens' in token_budget else None
    while True:
        actual_prompt = augment_prompt(prompt, strategies)
        body = build(actual_prompt)
        manifest = request_manifest(body, strategy_report=report, token_budget=token_budget, strategy_baseline=baseline)
        byte_over = limit is not None and manifest['text_utf8_bytes'] > limit
        token_status = manifest.get('token_measurement', {}).get('status', 'within_limit')
        token_over = token_status == 'source_exceeds_limit'
        strategy_status = manifest['strategy'].get('token_budget', {}).get('status', 'within_limit')
        strategy_over = strategy_status == 'source_exceeds_limit'
        unknown = token_status.startswith('unmeasured') or strategy_status.startswith('unmeasured')
        if unknown or not (byte_over or token_over or strategy_over) or not strategies:
            manifest['text_budget_utf8_bytes'] = limit
            manifest['budget_status'] = 'measurement_unavailable' if unknown else 'source_exceeds_limit' if byte_over or token_over or strategy_over else 'within_limit' if limit or token_budget else 'not_configured'
            return body, actual_prompt, manifest
        removed = strategies.pop()['version']
        for decision in report['recalled']:
            if decision['version'] == removed:
                decision['reason'] = 'strategy_token_budget' if strategy_over else 'context_token_budget' if token_over else 'context_budget'
        report['injected'] = [s['version'] for s in strategies]
        report['guidance_utf8_bytes'] = len(augment_prompt('',strategies).encode('utf-8')) if strategies else 0


def request_manifest(request, *, strategy_report, token_budget=None, strategy_baseline=None):
    messages, text_bytes, images = [], 0, 0
    for number, message in enumerate(request.get('messages', [])):
        parts = message.get('content', '')
        if isinstance(parts, str):
            size = len(parts.encode('utf-8'))
            image_count = 0
        elif isinstance(parts, list):
            size = sum(len(p.get('text', '').encode('utf-8')) for p in parts if p.get('type') == 'text')
            image_count = sum(p.get('type') == 'image_url' for p in parts)
        else:
            raise ValueError('Unsupported message content in context manifest')
        messages.append({'index': number, 'role': message['role'], 'text_utf8_bytes': size,
                         'images': image_count, 'content_sha256': digest(parts)})
        text_bytes += size
        images += image_count
    result = {'messages': messages, 'text_utf8_bytes': text_bytes, 'images': images,
            'image_tokens': 'unknown_provider_preprocessing', 'model_input_tokens': 'not_measured',
            'reserved_output_tokens': request.get('max_completion_tokens', request.get('max_tokens')),
            'strategy': deepcopy(strategy_report), 'truncated_source': False}
    if token_budget is not None:
        from .token_budget import measure_request
        result['token_measurement'] = measure_request(request, token_budget)
        # Local exact counts do not establish the remote server's preprocessing.
        result['model_input_tokens'] = 'not_verified_against_provider'
        if 'max_strategy_tokens' in token_budget:
            allowance = token_budget['max_strategy_tokens']
            if type(allowance) is not int or allowance < 0:
                raise ValueError('Strategy token allowance must be a nonnegative integer')
            count = result['token_measurement']['input_tokens']
            base_count = count if not strategy_report.get('injected') else (
                measure_request(strategy_baseline, token_budget)['input_tokens'] if strategy_baseline is not None else None)
            delta = count - base_count if count is not None and base_count is not None else None
            used = max(0, delta) if delta is not None else None
            result['strategy']['token_budget'] = {'limit': allowance, 'baseline_input_tokens': base_count,
                'incremental_input_tokens': used, 'signed_delta': delta,
                'basis': 'difference_of_complete_local_chat_templates',
                'status': 'unmeasured_strategy_baseline' if used is None else 'source_exceeds_limit' if used > allowance else 'within_limit'}
    return result
