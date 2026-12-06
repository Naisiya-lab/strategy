"""Evidence-based case planning; no benchmark labels or answers enter role requests."""
import json,re
from html.parser import HTMLParser
from pathlib import Path
from .storage import read,digest,immutable_json
from .trace_store import TraceStore


def profile_for(entry):
    text=' '.join(entry.get('experience',{}).get(k,'') for k in ('cue','lesson'))
    return 'coordinate_mapping' if all(k in text for k in ('data-source-row','data-local-row')) else None


def request_context(body):
    for message in body.get('messages',[]):
        if message.get('role')!='user':continue
        content=message.get('content')
        texts=[content] if isinstance(content,str) else [p.get('text','') for p in content or [] if p.get('type')=='text']
        for text in texts:
            try:
                value=json.loads(text)
                if isinstance(value,dict) and ('task' in value or 'question' in value):return value
            except ValueError:pass
    return {}


class MappedCells(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True);self.cells=[];self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag in ('td','th'):
            self.cell={'attrs':dict(attrs),'text':''}
        elif tag=='br' and self.cell is not None:self.cell['text']+=' '
    def handle_data(self,data):
        if self.cell is not None:self.cell['text']+=data
    def handle_endtag(self,tag):
        if tag in ('td','th') and self.cell is not None:
            self.cells.append(self.cell);self.cell=None


def input_facts(body):
    context=request_context(body);question=context.get('task',context.get('question',''))
    location_question=bool(re.search(r'[\"\']location[\"\']\s*:',question) and re.search(r'[\"\']value[\"\']\s*:',question))
    mapped=[];invalid=0
    for sub in context.get('subtables',[]):
        rows,cols=sub.get('source_rows',[]),sub.get('source_columns',[])
        if not rows or not cols or not re.fullmatch(r'[0-9a-f]{64}',str(sub.get('table_version',''))):continue
        parser=MappedCells();parser.feed(sub.get('html',''))
        for cell in parser.cells:
            attrs=cell['attrs']
            try:
                sr,sc,lr,lc=[int(attrs[k]) for k in ('data-source-row','data-source-col','data-local-row','data-local-col')]
                if lr<1 or lc<1 or rows[lr-1]!=sr or cols[lc-1]!=sc:raise ValueError('mapping differs')
                mapped.append({'value':' '.join(cell['text'].split()),'source':[sr,sc],'local':[lr,lc],
                               'source_table_id':sub.get('source_table_id'),'table_version':sub['table_version']})
            except (KeyError,ValueError,IndexError,TypeError):invalid+=1
    return {'location_question':location_question,'mapped_cells':mapped,'invalid_mappings':invalid,
            'nonidentity_mapping':any(c['source']!=c['local'] for c in mapped),
            'mapping_scope':'consistency_with_recorded_extraction_arrays; not_image_truth'}


def applicable(facts):
    return facts['location_question'] and facts['nonidentity_mapping'] and not facts['invalid_mappings']


def plan_cases(run,library,version,*,positive_limit=2,negative_limit=1):
    run=Path(run);entry=library.version(version);profile=profile_for(entry)
    result={'schema':'candidate_role_plan_v1','source_run':str(run.resolve()),'version':version,
            'profile':profile,'cases':[],'release_eligible':False}
    if profile is None or 'solve' not in entry['target_roles']:
        return dict(result,status='needs_validation_profile',reason='No supported deterministic condition/check for this candidate')
    rows=read(run/'selected.json');byid={r['id']:r for r in rows}
    origins={ref.split(':',1)[0] for ref in entry['evidence_refs'] if not ref.startswith('strategy:')}
    origin_images={byid[s]['image_sha256'] for s in origins if s in byid}
    if origins-set(byid):
        return dict(result,status='needs_source_identity',reason='Cannot exclude all generation images from this run')
    selected={'applicable':[],'counterexample':[]};seen=set();examined=0
    for row in rows:
        sid=row['id'];image=row.get('image_sha256')
        if not image or image in origin_images or image in seen:continue
        folder=run/'samples'/sid
        if not (folder/'result.json').exists():continue
        attempts=sorted((read(p) for p in (folder/'attempts').glob('*.json')),key=lambda a:(a.get('time',''),a.get('attempt_id','')))
        possibilities=[]
        for attempt in attempts:
            if attempt.get('role')!='solve' or not attempt.get('request_ref'):continue
            body=TraceStore(folder).request(attempt['request_ref']);facts=input_facts(body);examined+=1
            category='applicable' if applicable(facts) else 'counterexample'
            possibilities.append({'sample':sid,'attempt_id':attempt['attempt_id'],'request_sha256':digest(body),
                'image_sha256':image,'class':category,'facts':facts})
        # Prefer a genuinely applicable request within the sample over its earlier fallback.
        possibilities.sort(key=lambda p:p['class']!='applicable')
        for item in possibilities:
            kind=item['class'];limit=positive_limit if kind=='applicable' else negative_limit
            if len(selected[kind])<limit:
                selected[kind].append(item);seen.add(image);break
    result.update(cases=selected['applicable']+selected['counterexample'],examined_requests=examined,
                  excluded_generation_images=sorted(origin_images))
    return dict(result,status='ready' if all(selected.values()) else 'insufficient_cases',
                reason='' if all(selected.values()) else 'Need both actual nonidentity localization input and an independent counterexample')


def enqueue_candidate(library,candidate_snapshot,event_id):
    bundle=library.bundle(candidate_snapshot)
    versions=bundle['snapshot']['versions']
    job={'candidate_snapshot':candidate_snapshot,'event_id':event_id,
         'versions':[{'version':v,'profile':profile_for(bundle['entries'][v])} for v in versions],
         'status':'queued','release_eligible':False}
    immutable_json(library.root/'validation_jobs'/(event_id+'.json'),job)
    return job


def assess_pair(folder):
    """Diagnostic evidence, not a task-accuracy score or a publication decision."""
    from tool_loop_runtime.answer_text import normalize_structured_text
    from tool_loop_runtime.delivery import literals,records
    from tool_loop_runtime.protocol import decode
    folder=Path(folder);manifest=read(folder/'manifest.json')
    cases=manifest['validation_plan']['cases'];results=[]
    for case in cases:
        item={'sample':case['sample'],'class':case['class'],'arms':{}}
        jobs={j['side']:j for j in manifest['jobs'] if j['sample']==case['sample']}
        context=request_context(TraceStore(folder/'inputs').request(jobs['control']['request_ref']))
        question=context.get('task',context.get('question',''))
        # Parse explicit target declarations only. Unknown question styles remain unassessed.
        targets=re.findall(r"CELL VALUE\s+\d+\s*:\s*'([^'\r\n]*)'",question)
        for side in ('control','candidate'):
            path=folder/'responses'/(case['sample']+'_'+side+'.json')
            arm={'status':'missing_response'};item['arms'][side]=arm
            if not path.exists():continue
            response=read(path)['response'];arm['usage']=response.get('usage',{})
            choice=next(iter(response.get('choices',[])),{})
            message=choice.get('message',{})
            if choice.get('finish_reason')!='stop' or message.get('tool_calls'):
                arm['status']='incomplete_or_requires_tool_continuation';continue
            try:
                payload=decode(message.get('content',''),'solve')
                if payload.get('status')!='answered' or not isinstance(payload.get('answer'),str):
                    raise ValueError('No final answer')
            except (ValueError,TypeError,AttributeError):
                arm['status']='unparsed_final_response';continue
            answer,repairs=normalize_structured_text(payload['answer'])
            arm.update(answer=answer,representation_repairs=repairs,status='not_semantically_assessed')
            if '{{coord:' in answer:
                arm['status']='requires_coordinate_resolution'
                arm['coordinate_requests']=payload.get('coordinate_requests',[])
                continue
            if case['class']!='applicable' or not targets:continue
            predicted=list(records(literals(answer)));checks=[]
            for target in targets:
                anchors={tuple(c['source']) for c in case['facts']['mapped_cells'] if c['value']==target}
                matches=[r.get('location') for r in predicted if r.get('value')==target and 'location' in r]
                if not anchors:
                    checks.append({'target':target,'status':'unobserved_in_selected_evidence'});continue
                def valid(location):
                    return isinstance(location,(list,tuple)) and len(location)==2 and all(type(n) is int for n in location) and tuple(location) in anchors
                checks.append({'target':target,'status':'consistent' if len(matches)==1 and valid(matches[0]) else 'conflict'})
            arm['coordinate_checks']=checks
            arm['status']='conflict' if any(c['status']=='conflict' for c in checks) else 'consistent_with_recognized_mapping' if all(c['status']=='consistent' for c in checks) else 'inconclusive'
        a,b=item['arms']['control'],item['arms']['candidate']
        item['answers_equal_after_representation_repair']=a['answer']==b['answer'] if 'answer' in a and 'answer' in b else None
        results.append(item)
    return {'schema':'role_diagnostic_v1','cases':results,'denominator':len(cases),
            'release_eligible':False,'scope':'Coordinates checked against recorded recognized-table mappings, not the original image. Counterexample correctness requires independent review.'}
