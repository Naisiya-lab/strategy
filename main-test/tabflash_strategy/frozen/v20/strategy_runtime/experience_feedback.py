"""Bounded, source-linked use feedback. Never infer correctness from acceptance."""
from .storage import read


def collect_feedback(reader):
    counts = {}
    recent = []
    offset = 0
    while True:
        page = reader.list_events(kind='model_request', offset=offset, limit=100)
        for event in page['items']:
            payload = reader.store.objects.get(event['payload'])
            report = payload.get('context_manifest', {}).get('strategy', {})
            for version in report.get('injected', []):
                counts[version] = counts.get(version, 0) + 1
                recent.append({'version': version, 'role': event['role'], 'stage': event['stage'],
                               'event_id': event['event_id'], 'request_ref': payload.get('request_ref')})
                recent = recent[-8:]
        offset += len(page['items'])
        if offset >= page['total'] or not page['items']:
            break
    result = read(reader.sample / 'result.json')
    validation=result.get('answer_validation') or {}
    structure=validation.get('structure') or {}
    checker=result.get('checker_output') or {}
    signals={'recognized_table_issues':len(structure.get('issues') or []),
             'coordinate_conversion_errors':len(validation.get('coordinate_errors') or []),
             'checker_issues':len(checker.get('issues') or [])}
    finals=reader.list_events(kind='final_answer',limit=1)
    final=reader.list_events(kind='final_answer',offset=finals['total']-1,limit=1)['items'][0] if finals['total'] else None
    return {'injected_versions': counts, 'recent_injections': recent,
            'injections_truncated': sum(counts.values()) > len(recent),
            'execution_status': result.get('execution_status'),
            'verification_status': result.get('verification_status'),
            'rework_used': result.get('rework_used'),
            'observed_check_signals':signals,
            'final_event_id':final['event_id'] if final else None,
            'evidence_status': 'observed_use_only; checker acceptance is not effectiveness',
            'details': 'Read final event for conflicts and answers; request event for exact injected text.'}
