"""Bounded pointers to decision evidence, rather than the start of transport logs."""


def key_events(reader):
    buckets = {}
    attempts = {}
    total = 0
    def retain(group, small):
        values = buckets.setdefault(group, [])
        if len(values)<2:values.append(small)
        else:values[-1]=small
    while True:
        page = reader.list_events(offset=total, limit=100)
        for event in page['items']:
            role, kind = event['role'], event['kind']
            stage = event['stage'].lower()
            if kind == 'final_answer':
                group = 'final'
            elif kind == 'model_attempt' and role in ('select', 'solve', 'check'):
                # One call is persisted before and after parsing. Its pending/null
                # snapshot is not an independent failed call or a repair outcome.
                metadata = reader.store.objects.fields(event['payload'], ['attempt_id'], max_chars=512)
                identity = (metadata.get('data') or {}).get('attempt_id')
                key = (role, identity) if isinstance(identity,str) and identity else (role,event['event_id'])
                small = {k:event[k] for k in ('event_id','kind','role','stage')}
                if key in attempts:
                    attempts[key]['latest']=small
                else:
                    attempts[key]={'latest':small}
                continue
            elif kind == 'model_request' and role in ('select', 'solve', 'check'):
                group = 'strategy_'+role
            elif kind not in ('wire_request', 'wire_response') and any(
                    term in stage for term in ('repair', 'rework', 'fallback', 'direct')):
                group = 'recovery'
            elif kind == 'tool_execution':
                group = 'tool'
            else:
                continue
            small = {key: event[key] for key in ('event_id', 'kind', 'role', 'stage')}
            retain(group,small)
        total += len(page['items'])
        if total >= page['total'] or not page['items']:
            break
    # Dict insertion order preserves the chronological first occurrence of each
    # actual attempt, while the selected event is its latest recorded state.
    for (role,_),attempt in attempts.items():retain(role,attempt['latest'])
    items, seen = [], set()
    for group in ('final', 'select', 'solve', 'check', 'recovery', 'tool',
                  'strategy_select', 'strategy_solve', 'strategy_check'):
        values = buckets.get(group, [])
        if group == 'final' or group.startswith('strategy_'):
            values = values[-1:]
        for event in values:
            if event['event_id'] not in seen:
                items.append(event); seen.add(event['event_id'])
    return {'selection': 'key_decisions_first_and_latest_attempts', 'items': items,
            'total': total, 'has_more': total > len(items),
            'next_offset': 0, 'paging': 'kind=events starts a separate chronological listing'}
