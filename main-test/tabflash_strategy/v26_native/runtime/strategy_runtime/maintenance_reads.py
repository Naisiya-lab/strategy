"""Bounded maintenance navigation; immutable source files remain authoritative."""
from pathlib import Path
from .storage import canonical, safe_id
from .validation import file_hash
from .trace_reader import TraceReader
from .learning_views import text_page, strategy_page
from .maintenance_interface import resolve_version


def case_overview(case, *, current=False):
    keys = ('case_id', 'category', 'question', 'summary_evidence_ref', 'final_event_id')
    value = {k: case[k] for k in keys}
    # A history index is navigational, never silently presented as the whole question.
    if not current and len(value['question']) > 240:
        value['question'] = value['question'][:240]
        value['question_truncated'] = True
    value['summary'] = {k:v for k,v in case['summary'].items() if k not in ('id','counts')}
    if current:
        catalog = case['events']
        value['events'] = dict(catalog, items=[{k:e[k] for k in ('event_id','role','kind','stage') if k in e}
                                                for e in catalog['items']])
    if case.get('independent_assessment'):
        value['independent_assessment'] = case['independent_assessment']
        value['assessment_evidence_ref'] = case['assessment_evidence_ref']
    value['details_read_kind'] = 'case'
    value['strategy_use'] = case.get('usage_feedback',{}).get('injected_versions',{})
    if value['strategy_use']:
        value['observed_check_signals']=case.get('usage_feedback',{}).get('observed_check_signals',{})
    value['feedback_read_kind'] = 'feedback'
    return value


def resolve_case_query(query, cases):
    """Infer only a missing event owner within the already frozen readable cases."""
    if not isinstance(query, dict):
        return query
    if query.get('case_id') or not query.get('event_id'):
        return query
    if query.get('kind') not in (None, 'event', 'events', 'raw_event'):
        return query
    matches = [c for c in cases if query['event_id'] in c['event_files']]
    if len(matches) > 1:
        raise ValueError('Event belongs to multiple selected cases; supply case_id')
    if len(matches) == 1:
        return dict(query, case_id=matches[0]['case_id'])
    return query


def read_query(query, *, cases, known, library, saved_views, object_refs, max_chars, index_query):
    """Return (view, readable evidence refs); this function cannot publish or grant refs."""
    if not isinstance(query, dict):
        raise ValueError('Each evidence request must be an object')
    query = resolve_case_query(query, cases)
    kind = query.get('kind')
    if kind == 'events' and query.get('event_id'):
        kind = 'event'  # A concrete identity takes precedence over a plural catalog alias.
    offset = query.get('offset', 0)
    if type(offset) is not int or offset < 0:
        raise ValueError('Read offset must be nonnegative')
    if kind == 'strategies':
        return {'metadata_only':True, 'view':strategy_page(known, offset, query=index_query)}, []
    if kind == 'view':
        if query.get('view_id') not in saved_views:
            raise ValueError('Unknown prior view')
        return saved_views[query['view_id']], []
    if kind in ('strategy', 'strategy_support'):
        supplied=query.get('version') or query.get('strategy_id') or query.get('sha256')
        version=resolve_version(supplied,known)
        if query.get('version') and query.get('strategy_id') and resolve_version(query['strategy_id'],known)!=version:
            raise ValueError('Conflicting strategy_id and version')
        # sha256 is already exposed by the read tool. Accept it only as an exact
        # version for explicit strategy reads, never as a broader object lookup.
        if query.get('sha256') and query['sha256'] != version:
            raise ValueError('Conflicting strategy identity and sha256')
        if version not in known:
            raise ValueError('Strategy is outside the current snapshot')
        value = known[version] if kind == 'strategy' else library.support(version)
        fields = query.get('fields')
        if fields:
            if not isinstance(fields, list) or any(not isinstance(f,str) for f in fields):
                raise ValueError('fields must be a list of names')
            value = {f:value[f] for f in fields if f in value}
        return {'version':version, 'resolved_from':supplied, 'view':text_page(value, offset, max_chars)}, ['strategy:'+version]
    case = next((c for c in cases if c['case_id'] == query.get('case_id')), None)
    if case is None:
        raise ValueError('Unknown selected case; use a case_id from cases')
    if file_hash(Path(case['sample_dir'])/'result.json') != case['result_sha256']:
        raise ValueError('Maintenance source changed')
    reader = TraceReader(case['sample_dir'])
    if kind == 'feedback':
        value=case.get('usage_feedback',{})
        refs=[case['case_id']+':'+e['event_id'] for e in value.get('recent_injections',[])]
        if value.get('final_event_id'):refs.append(case['case_id']+':'+value['final_event_id'])
        return {'case_id':case['case_id'],'view':text_page(value,offset,max_chars)}, refs
    if kind == 'stage':
        role=query.get('role')
        if role not in ('select','solve','check'):
            raise ValueError('stage requires role select, solve or check')
        events=[e for e in case['events']['items'] if e['kind']=='model_attempt' and e['role']==role]
        if not events:raise ValueError('No frozen model attempts for requested role')
        views=[];refs=[]
        for event in events[:2]:
            item,found=read_query({'case_id':case['case_id'],'event_id':event['event_id'],
                'offset':offset},cases=cases,known=known,library=library,saved_views=saved_views,
                object_refs=object_refs,max_chars=max(1,max_chars//max(1,len(events[:2]))),index_query=index_query)
            views.append(item);refs.extend(found)
        return {'case_id':case['case_id'],'role':role,'view':{'items':views},
                'scope':'first/latest role outputs; full input via event fields or request_ref'},refs
    if kind in ('case', 'binding'):
        value = (case['execution_strategy_binding'] if kind == 'binding' else
                 {k:case[k] for k in ('question','summary','events','execution_strategy_binding')})
        if kind == 'case':
            value = dict(value, events={**case['events'], 'items':[
                {k:e[k] for k in ('event_id','role','kind','stage') if k in e}
                for e in case['events']['items']]})
        return {'case_id':case['case_id'], 'metadata_only':True,
                'view':text_page(value, offset, max_chars)}, []
    if kind == 'artifact':
        key = (case['case_id'], query.get('sha256'))
        if key not in object_refs:
            raise ValueError('Read the event containing this object reference first')
        object_ref, ref = object_refs[key]
        view = reader.artifact(object_ref, offset=offset, max_chars=max_chars)
        return {'case_id':case['case_id'], 'evidence_ref':ref, 'object_sha256':key[1], 'view':view}, [ref]
    if kind == 'events':
        from .frozen_events import frozen_event_page
        view = frozen_event_page(case['sample_dir'], case['event_files'], offset=offset, limit=6)
        view['items'] = [{k:e[k] for k in ('event_id','role','kind','stage') if k in e} for e in view['items']]
        return {'case_id':case['case_id'], 'metadata_only':True, 'view':view}, []
    eid = query.get('event_id')
    if not eid:
        raise ValueError('Supply event_id, or kind=events to find it')
    if eid not in case['event_files'] or file_hash(Path(case['sample_dir'])/'evidence/events'/(safe_id(eid)+'.json')) != case['event_files'][eid]:
        raise ValueError('Evidence event is outside the frozen batch or has changed')
    if query.get('fields') is None and kind != 'raw_event':
        view = reader.learning_event(eid, max_chars=max_chars, offset=offset)
    elif kind != 'raw_event':
        from .maintenance_event_views import event_view
        view = event_view(reader,eid,query.get('fields'),max_chars=max_chars,offset=offset)
    else:
        view = reader.event(eid, query.get('fields'), max_chars=max_chars, offset=offset)
    # Preserve body, pagination and object references; omit repeated transport metadata.
    view['event'] = {k:view['event'][k] for k in ('event_id','role','kind','stage') if k in view['event']}
    ref = case['case_id']+':'+eid
    refs = [] if view.get('missing_fields') and view.get('data') == {} else [ref]
    return {'case_id':case['case_id'], 'evidence_ref':ref, 'view':view}, refs
