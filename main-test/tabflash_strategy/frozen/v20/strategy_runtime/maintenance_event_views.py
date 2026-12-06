"""Model-facing field aliases and bounded independent input/output pages."""
import json
from .storage import read,safe_id


def event_view(reader, event_id, fields, *, max_chars, offset=0):
    event=read(reader.store.root/'events'/(safe_id(event_id)+'.json'))
    if isinstance(fields,str):fields=[fields]
    if not isinstance(fields,(list,tuple)) or fields==['*']:
        return reader.event(event_id,fields,max_chars=max_chars,offset=offset)
    # Scan names only. Never load long table inputs to discover their keys.
    catalog=reader.store.objects.fields(event['payload'],[],max_chars=2)
    available=set(catalog['available_fields'])
    if event['kind']=='model_request' and 'input' in fields and 'input' not in available and 'request_ref' in available:
        other=[f for f in fields if f!='input']
        if not other or max_chars>=2:
            link=reader.store.objects.fields(event['payload'],['request_ref'],max_chars=1024)['data']['request_ref']
            budget=max_chars-max_chars//2 if other else max_chars
            page=reader.store.objects.page(link,offset=offset,max_chars=budget,raw_json=True)
            partial=offset>0 or page['has_more']
            inputs={'data':None if partial else json.loads(page['text']),
                    'preview':page['text'] if partial else None,'offset':offset,
                    'next_offset':page['next_offset'],'total_chars':page['total_chars'],
                    'truncated':page['has_more'],'missing_fields':[],'data_ref':link,
                    'scope':'Stored request body; images remain immutable references, not expanded image bytes.'}
            pages={'input':inputs};missing=[]
            if other:
                extra=reader.event(event_id,other,max_chars=max_chars//2,offset=offset)
                pages['event_fields']={k:v for k,v in extra.items() if k not in ('event','data_ref')}
                missing=extra['missing_fields']
            return {'event':event,'data_ref':event['payload'],'data':None,'field_pages':pages,
                    'missing_fields':missing,'truncated':any(p['truncated'] for p in pages.values()),
                    'field_resolution':{'input':'request_ref -> stored request body'},
                    'read_hint':'Input is the actual stored request, including messages, not an inferred role context. Continue fields=[input] using its next_offset. A model_request has no model output.'}
    aliases={}
    if event['kind']=='model_attempt':
        aliases={'answer':'output','text':'output','content':'output','output_text':'output'}
        if event['role']=='solve':aliases['solver_output']='output'
        if event['role']=='check':aliases['checker_output']='output'
    elif event['kind']=='final_answer':
        aliases={'output':'answer','final_answer':'answer','text':'answer','content':'answer','output_text':'answer'}
    elif event['kind']=='tool_execution':
        aliases={'input':'arguments','output':'response','tool_input':'arguments','tool_output':'response',
                 'text':'response','content':'response'}
    resolved=[];mapping={}
    for field in fields:
        target=field if field in available else aliases.get(field,field)
        if target not in available:target=field
        mapping[field]=target
        if target not in resolved:resolved.append(target)
    if event['kind']=='model_attempt' and 'input' in resolved and 'output' in resolved and max_chars>=2:
        # A long input must not occupy the output's page. Read follow-up pages by field.
        output_fields=[f for f in resolved if f!='input']
        output_budget=max_chars-max_chars//2
        output=reader.event(event_id,output_fields,max_chars=output_budget,offset=offset)
        inputs=reader.event(event_id,['input'],max_chars=max_chars//2,offset=offset)
        pages={'output_fields':{k:v for k,v in output.items() if k not in ('event','data_ref')},
               'input':{k:v for k,v in inputs.items() if k not in ('event','data_ref')}}
        view={'event':event,'data_ref':event['payload'],'data':None,'field_pages':pages,
              'truncated':output['truncated'] or inputs['truncated'],
              'missing_fields':output['missing_fields']+inputs['missing_fields'],
              'read_hint':'Input and output have independent pages. Continue a field with fields=[input] or fields=[output] and its next_offset.'}
    else:
        view=reader.event(event_id,resolved,max_chars=max_chars,offset=offset)
    if any(k!=v for k,v in mapping.items()):
        view['field_resolution']=mapping
        view['field_resolution_note']='Aliases select stored fields verbatim; output may contain the full role response, not just answer text.'
    return view
