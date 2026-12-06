"""Small learning surfaces. Raw evidence remains authoritative and recoverable."""
from .storage import canonical


def strategy_page(entries, offset=0, limit=8, query="") :
    if type(offset) is not int or offset < 0:
        raise ValueError('Strategy index offset must be nonnegative')
    import re
    terms = set(re.findall(r'\w+', query.lower()))
    def rank(version):
        entry = entries[version]
        text = ' '.join([entry['experience']['cue'], *entry['trigger_terms']]).lower()
        return (-sum(t in text for t in terms), version)
    keys = sorted(entries, key=rank)
    items = []
    for version in keys[offset:offset+limit]:
        entry = entries[version]
        cue = entry['experience']['cue']
        items.append({'version':version, 'strategy_id':entry['strategy_id'],
                      'target_roles':entry['target_roles'], 'cue_preview':cue[:200],
                      'preview_truncated':len(cue)>200})
    return {'items':items, 'total':len(keys),
            'next_offset':offset+limit if offset+limit<len(keys) else None}


def text_page(value, offset=0, limit=3000):
    if type(offset) is not int or offset < 0:
        raise ValueError('Read offset must be nonnegative')
    text = canonical(value).decode('utf-8')
    end = min(len(text), offset+limit)
    return {'text':text[offset:end], 'offset':offset,
            'next_offset':end if end<len(text) else None, 'total_chars':len(text),
            'has_more':end<len(text)}


def intent_text(context):
    # Deliberately exclude HTML, tool metadata and upstream narrative. They can
    # describe spans even when the question asks for an unrelated operation.
    return canonical({key:context[key] for key in ('task','question') if key in context}).decode('utf-8').lower()


def event_fields(kind):
    """Project only the envelope, never remove keys inside table/user data."""
    return {
        'model_attempt':['output','attempt_id','protocol','request_ref','parent_attempt_id','interface','image_attached','image_count'],
        'tool_execution':['tool','arguments','response','round','role'],
        'model_request':['request_ref','interface','parent_attempt_id','context_manifest'],
        'wire_request':['request_ref','request_adjustments'],
        'wire_response':['choices'],
        'checkpoint':['identity','artifact_refs','target','round','stage'],
        # The effective checker includes unresolved host conflicts. Keep this
        # decision readable independently of a large answer/validation duplicate.
        'final_answer':['execution_status','verification_status','termination_reason',
                        'rework_used','checker_output','execution_architecture',
                        'answer_evidence_status','actual_execution_path','capability_summary'],
    }.get(kind)
