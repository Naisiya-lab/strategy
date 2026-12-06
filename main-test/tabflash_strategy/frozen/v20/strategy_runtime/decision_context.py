"""Keep a bounded selection of already-read facts visible at maintenance submission."""
import json
from .storage import canonical,digest


def compact(view,current_case):
    if view.get('error') or view.get('metadata_only'):return None
    data=view.get('view',{})
    if view.get('version'):
        if data.get('has_more') or data.get('offset',0):return None
        try:entry=json.loads(data.get('text',''))
        except (ValueError,TypeError):return None
        experience=entry.get('experience',{})
        if not experience.get('lesson'):return None
        return 0,{'version':view['version'],'cue':experience.get('cue'),
                  'lesson':experience['lesson'],'target_roles':entry.get('target_roles')}
    if view.get('case_id')!=current_case:return None
    if 'field_pages' in data:
        output=data['field_pages'].get('output_fields',{})
        if output.get('truncated') or output.get('offset',0):return None
        data={**output,'event':data.get('event',{})}
    if data.get('truncated'):return None
    event=data.get('event',{});body=data.get('data')
    if not isinstance(body,dict):return None
    kind=event.get('kind')
    if kind=='final_answer':
        fields=('answer','answer_validation','checker_output','rework_used','execution_status','verification_status','termination_reason','execution_architecture','capability_summary','answer_evidence_status')
        priority=1
    elif kind=='tool_execution' and body.get('tool')=='map_coordinates':
        fields=('tool','arguments','response');priority=2
    elif kind=='model_attempt' and body.get('output') is not None:
        fields=('attempt_id','protocol','output','interface');priority=3
    else:return None
    return priority,{'evidence_ref':view.get('evidence_ref'),'event':event,
                     'facts':{k:body[k] for k in fields if k in body}}


def with_decision_evidence(context,saved_views,limit):
    """No new reads or generated summaries; count retained facts in the same byte budget."""
    result=dict(context);result.pop('decision_evidence',None)
    active=context.get('read_results',[])
    active_size=sum(len(canonical(v)) for v in active)
    budget=max(0,min(6000,limit//2,limit-active_size))
    current=next(iter(context.get('cases',[])),{}).get('case_id')
    active_ids={digest(v) for v in active};items=[]
    for view_id,view in saved_views.items():
        if view_id in active_ids:continue
        item=compact(view,current)
        if item:items.append((item[0],view_id,item[1]))
    # Prefer relevant procedures, final outcome and mapping evidence; latest read
    # wins ties. Text and numeric values are copied verbatim, never summarized.
    chosen=[];used=0;omitted=[]
    for priority,view_id,facts in sorted(reversed(items),key=lambda v:v[0]):
        entry={'view_id':view_id,**facts};size=len(canonical(entry))
        if used+size<=budget:chosen.append(entry);used+=size
        else:omitted.append(view_id)
    if items:
        result['decision_evidence']={'scope':'previously_read_facts_not_correctness_labels',
            'items':chosen,'omitted_views':omitted,'retained_bytes':used,'budget_bytes':budget,
            'active_plus_retained_bytes':active_size+used}
    return result
