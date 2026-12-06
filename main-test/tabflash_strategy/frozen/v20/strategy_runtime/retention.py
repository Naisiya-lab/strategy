"""Retention for new successful calls only. Historical runs are never swept."""
def prepare_response(raw, options):
    omitted = 0
    if not options.get('retain_reasoning', False):
        for choice in raw.get('choices', []):
            message = choice.get('message') or {}
            for key in ('reasoning_content', 'reasoning'):
                value = message.pop(key, None)
                if isinstance(value,str):omitted += len(value)
    raw['_retention'] = {'reasoning_retained':bool(options.get('retain_reasoning',False)),
                         'reasoning_chars_omitted':omitted}
    stream = raw.get('_stream', {})
    path = stream.get('event_file')
    if path and not options.get('retain_stream_events', False):
        stream['event_file'] = None
        stream['retention'] = 'aggregate_response; fragments removed after durable save'
        return path
    return None
