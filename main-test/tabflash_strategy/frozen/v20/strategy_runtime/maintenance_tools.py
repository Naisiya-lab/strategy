"""Native maintenance actions; all evidence results originate in the host."""
import json
from .maintenance_interface import parse_reply


def enabled(cfg):
    mode = cfg.get('maintenance_interface', 'auto')
    return mode == 'tools' or (mode == 'auto' and
        str(cfg.get('models', {}).get('solve', '')).lower() == 'glm-5.3-flash')


def definitions(submit_only=False):
    actions = [('submit_update', 'Submit candidate changes or an explicit no-change decision.',
                {'proposals': {'type': 'array', 'description':'Empty list means no update. Each add/revise/merge requires experience, evidence_refs, target_roles and trigger_terms.', 'items': {'type': 'object', 'properties': {
                    'operation': {'type':'string','enum':['add','revise','merge','retire','unchanged'],'description':'Defaults to add. Prefer an empty proposals list for no change.'},
                    'sources': {'type':'array','items':{'type':'string'},'description':'Inspected versions: one for revise/retire, at least two for merge.'},
                    'experience': {'type':'object','properties': {k:{'type':'string','minLength':1} for k in ('cue','lesson','evidence')},'required':['cue','lesson','evidence']},
                    'evidence_refs': {'type':'array','minItems':1,'items':{'type':'string'},'description':'Exact case_id:event_id references already supplied in this session; required for changes.'},
                    'observed_facts': {'type':'array','items':{'type':'string'},'description':'Required for retirement; otherwise derived from experience.evidence.'},
                    'target_roles': {'type':'array','minItems':1,'items':{'type':'string','enum':['select','solve','check']}},
                    'role_lessons': {'type':'object','additionalProperties':{'type':'string'}},
                    'trigger_terms': {'type':'array','minItems':1,'items':{'type':'string'}}},
                    'anyOf':[{'required':['experience','evidence_refs','target_roles','trigger_terms']},
                             {'properties':{'operation':{'enum':['retire']},'sources':{'minItems':1,'maxItems':1}},'required':['operation','sources','evidence_refs','observed_facts']},
                             {'properties':{'operation':{'enum':['unchanged']}},'required':['operation']}] }},
                 'no_change_reason': {'type': 'string'}}, ['proposals'])]
    if not submit_only:
        for name, desc in [('read_evidence', 'Read trace events, artifacts or saved views.'),
                           ('read_strategy', 'Read existing strategies or their supporting evidence.')]:
            actions.append((name, desc, {'requests': {'type': 'array', 'items': {'type': 'object', 'properties': {
                                            'role': {'type':'string','description':'For kind=stage: select, solve or check; first/latest outputs in one read.'},
                                            'kind': {'type':'string','description':'feedback shows actual injected versions; stage reads related outputs; events lists metadata only when event_id is absent; event reads a concrete event.'}, 'case_id': {'type':'string'},
                                            'event_id': {'type':'string'}, 'version': {'type':'string'},
                                            'strategy_id': {'type':'string','description':'Unique identity in the frozen snapshot; alternatively supply version.'},
                                            'sha256': {'type':'string'}, 'view_id': {'type':'string'},
                                            'fields': {'type':'array','items':{'type':'string'}},
                                            'offset': {'type':'integer','minimum':0},
                                            'max_chars': {'type':'integer','minimum':1,'maximum':3000}}}},
                                        'working_notes': {'type': 'string'}}, ['requests']))
    return [{'type': 'function', 'function': {'name': name, 'description': desc,
             'parameters': {'type': 'object', 'properties': props, 'required': required}}}
            for name, desc, props, required in actions]


def normalize_reads(requests):
    """Unwrap only redundant read/action envelopes; never infer IDs or merge values."""
    if isinstance(requests, dict):
        requests = [requests]
    if not isinstance(requests, list):
        return requests
    result = []
    for item in requests:
        if isinstance(item, dict) and 'requests' in item:
            if set(item) - {'action', 'requests'} or item.get('action', 'read') != 'read':
                raise ValueError('Ambiguous nested read envelope')
            nested = normalize_reads(item['requests'])
            if not isinstance(nested, list):
                raise ValueError('Nested requests must be a list')
            result.extend(nested)
        else:
            result.append(item)
    return result


def decode(message):
    calls = message.get('tool_calls') or []
    if not calls:
        return parse_reply(message.get('content') or '')
    actions = []
    ids = set()
    for call in calls:
        identity = call.get('id')
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError('Invalid or repeated tool call identity')
        ids.add(identity)
        fn = call.get('function', {})
        name = fn.get('name')
        if name not in ('read_evidence', 'read_strategy', 'submit_update'):
            raise ValueError('Unknown maintenance tool')
        args = parse_reply(fn.get('arguments') or '')
        if 'read_results' in args:
            raise ValueError('Tool results must come from the host')
        if name == 'submit_update':
            actions.append(dict(args, action='propose'))
        else:
            requests = normalize_reads(args.get('requests'))
            if not isinstance(requests, list) or not requests:
                raise ValueError('Supply nonempty read requests')
            # The native tool name already selects strategy reading. Preserve it
            # when flattening parallel calls; do not require a redundant kind.
            if name == 'read_strategy':
                requests = [dict(r, kind='strategy') if isinstance(r, dict)
                            and 'kind' not in r and (r.get('strategy_id') or r.get('version'))
                            and not any(r.get(k) for k in ('event_id', 'sha256', 'view_id'))
                            else r for r in requests]
            actions.append(dict(args, action='read', requests=requests))
    if any(a['action'] == 'propose' for a in actions):
        if len(actions) != 1:
            raise ValueError('Submit separately after receiving evidence results')
        return actions[0]
    return {'action': 'read', 'requests': [r for a in actions for r in a['requests']],
            'working_notes': '\n'.join(a.get('working_notes', '') for a in actions)}


def exchange_messages(context):
    calls = context.get('_tool_calls') or []
    if not calls:
        return []
    # Parallel reads form one host batch. Send its results once, not once per call.
    messages = [{'role': 'assistant', 'content': None, 'tool_calls': calls}]
    for index, call in enumerate(calls):
        result = ({'read_results': context.get('read_results', []),
                   'validation_errors': context.get('validation_errors', [])} if index == 0 else
                  {'batch_results_in_tool_call': calls[0]['id']})
        messages.append({'role': 'tool', 'tool_call_id': call['id'],
                         'content': json.dumps(result, ensure_ascii=False)})
    return messages
