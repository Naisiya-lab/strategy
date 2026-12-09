"""Offline protocol and deterministic-tool replay against the recorded input."""
from pathlib import Path
from .storage import read
from .candidate_validation import request_context
from tool_loop_runtime.protocol import decode
from tool_loop_runtime.communication import ToolSession,wire_subtables,resolve_answer
from tool_loop_runtime.delivery import deliver
from table_tools import TableTools,ProgramError


def rebuild_extraction(source_sample,body,work):
    """Reject mismatched evidence; never reconstruct table facts from gold answers."""
    context=request_context(body);subtables=context.get('subtables',[])
    versions={s.get('table_version') for s in subtables}
    if len(versions)!=1 or not all(versions):raise ValueError('No unique recorded table version')
    version=next(iter(versions));source_sample=Path(source_sample)
    understanding=None
    for path in sorted(source_sample.glob('*_understand.json')):
        output=read(path).get('output',{})
        try:service=TableTools(source_sample.name,output)
        except ProgramError:continue
        if service.table_version==version:
            understanding=output;break
    if understanding is None:raise ValueError('Recognized source version unavailable')
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    session=ToolSession({'id':source_sample.name},understanding,work,'audit_')
    regions=[]
    for sub in subtables:
        rows,cols=sub['source_rows'],sub['source_columns']
        if not rows or not cols or rows!=list(range(rows[0],rows[-1]+1)) or cols!=list(range(cols[0],cols[-1]+1)):
            raise ValueError('Cannot faithfully rebuild this extraction')
        regions.append({'id':sub['id'],'source_table_id':sub['source_table_id'],
                        'rows':[rows[0],rows[-1]],'columns':[cols[0],cols[-1]]})
    extraction=session.extract({'regions':regions},session.catalog())
    if wire_subtables(extraction)!=subtables:raise ValueError('Rebuilt extraction differs from actual request')
    return session,extraction


def materialize(response,body,source_sample,work):
    choice=next(iter(response.get('choices',[])),{})
    message=choice.get('message',{})
    if choice.get('finish_reason')!='stop' or message.get('tool_calls'):
        return {'status':'incomplete_or_requires_model_continuation'}
    try:payload=decode(message.get('content',''),'solve')
    except ValueError as exc:return {'status':'unparsed_response','error':str(exc)}
    record={'raw_answer':payload['answer']}
    if '{{coord:' in payload['answer']:
        try:
            session,extraction=rebuild_extraction(source_sample,body,work)
            payload,resolution=resolve_answer(payload,session,extraction)
        except (ValueError,KeyError,OSError,ProgramError) as exc:
            return dict(record,status='coordinate_evidence_unavailable',error=str(exc))
        record['resolution']=resolution
        if resolution['errors'] or resolution['unresolved_references']:
            return dict(record,status='coordinate_resolution_failed')
    context=request_context(body)
    payload,delivery=deliver(context.get('task',context.get('question','')),payload)
    return dict(record,status='materialized',answer=payload['answer'],delivery=delivery)
