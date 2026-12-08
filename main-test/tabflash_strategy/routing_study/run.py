"""Paired strategy-only prompt experiment on frozen R3 first-turn requests."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import read, save
from launch import gpu_list

GROUPS = ('json_plain', 'json_examples', 'tagged_plain', 'tagged_examples')
DUTY = """You are the strategy agent. The user's quoted task is for the solver. Inspect the task and image only to decide how the team should gather evidence. Do not answer the task or report cell values. The host always appends solve and check.
Choose optional roles in order: none, understand, select, or understand followed by select. Understand transcribes the full table. Select takes an image_crop or reads a structured_region. An initial structured_region requires understand first. Assign each chosen role a concrete evidence task. A crop is optional. Give one reason. Use only applicable catalog experience IDs. You may authorize up to four conditional evidence branches. Do not repeat transcription."""
FORM = {
'json': 'Return one JSON plan with optional_roles (array; [] means none), reason (text), tasks (role to instruction), and selection_evidence if selecting. Optional experience_ids maps each role or routing to an array of IDs. Optional supplement_conditions is an array with id, role, when, task and, for select, evidence_kind.',
'tagged': 'Return a labeled plan. Write ROUTE: none, understand, select, or understand,select (choose one); REASON: explanation; one UNDERSTAND: or SELECT: assignment for each chosen role. With select add KIND: image_crop or structured_region. Put each field on its own line. Optional SOLVE: or CHECK: assignment; EXPERIENCE: role | comma-separated IDs; BRANCH: id | role | when | task | kind (omit kind for understand).'}
EXAMPLES = [
 ([], 'The original image covers the requested evidence.', {}, None),
 (['select'], 'A local view can clarify the marked boundary.', {'select':'Locate the border and its immediate neighbors.'}, 'image_crop'),
 (['understand'], 'The question depends on the layout across the whole table.', {'understand':'Transcribe the complete table including empty cells and spans.'}, None),
 (['understand','select'], 'The requested region needs its parent headers in the full structure.', {'understand':'Transcribe the complete table with headers.', 'select':'Extract the requested region and its parent headers.'}, 'structured_region')]

def example(fmt, v):
    route, reason, tasks, kind = v
    if fmt == 'json':
        obj = dict(optional_roles=route, reason=reason, tasks=tasks)
        if kind: obj['selection_evidence'] = kind
        return json.dumps(obj)
    lines = ['ROUTE: '+(','.join(route) or 'none'), 'REASON: '+reason]
    lines.extend(k.upper()+': '+v for k,v in tasks.items())
    if kind: lines.append('KIND: '+kind)
    return '\n'.join(lines)

def prompt(group):
    fmt, variant = group.split('_')
    s = DUTY+'\n'+FORM[fmt]
    if variant=='examples':
        s += '\nExamples of possible plans. Choose for the current task.\n'+'\n\n'.join(example(fmt,v) for v in EXAMPLES)
    return s

def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def parse(text, fmt):
    from tool_loop_runtime.protocol import decode_with_audit
    from tool_loop_runtime.tabflash_formats import tagged
    import re
    clean = text.strip()
    fence = re.fullmatch(r'```(?:json|text)?\s*\n(.*?)\s*```', clean, re.I|re.S)
    if fence: clean = fence[1].strip()
    if fmt=='tagged':
        clean = json.dumps(tagged(clean))
    else:
        from tool_loop_runtime.wire_json import DECODER
        if not isinstance(DECODER.decode(clean),dict): raise ValueError('One JSON plan object required.')
    return decode_with_audit(clean,'adaptive_strategy_evidence')[0]

def load_cases(source):
    from strategy_runtime.trace_store import TraceStore
    rows=read(source/'selected.json')
    cases=[]
    for row in rows:
        sid=row['id']; folder=source/'samples'/sid
        logs=[read(p) for p in (folder/'attempts').glob('r00_initial_strategy_*.json')]
        initial=sorted((a for a in logs if a['protocol']['format_retry_index']==0),key=lambda a:a['time'])
        if not initial: raise ValueError('Missing first strategy call: '+sid)
        body=TraceStore(folder).request(initial[0]['request_ref'])
        if [m['role'] for m in body['messages']]!=['system','user'] or body.get('tools'):
            raise ValueError('Unexpected initial strategy messages: '+sid)
        cases.append((sid,row['task_type'],body))
    if not cases or len({s for s,t,b in cases})!=len(cases): raise ValueError('Empty or duplicate source cases')
    return cases

def run_job(job,out,call):
    sid,task,group,body=job
    path=out/'results'/group/(sid+'.json')
    if path.exists(): return
    b=deepcopy(body); b['messages'][0]['content']=prompt(group)
    attempts=[]
    for n in range(3):
        ap=out/'attempts'/group/sid/(str(n)+'.json')
        key=digest(b)
        if ap.exists():
            a=read(ap)
            if a['request_sha256']!=key: raise ValueError('Saved attempt input changed')
        else:
            reply=call(b); c=reply['choices'][0]
            a=dict(request_sha256=key,text=c['message']['content'] or '',finish=c['finish_reason'],usage=reply.get('usage',{}))
            save(ap,a)
        try:
            plan=parse(a['text'],group.split('_')[0]); error=None
        except (ValueError, TypeError, KeyError) as exc:
            plan=None; error=str(exc)
        alternate = None
        if plan is None:
            try:
                alternate = parse(a['text'], 'tagged' if group.startswith('json_') else 'json')['optional_roles']
            except (ValueError, TypeError, KeyError):
                pass
        attempts.append(dict(index=n,error=error,finish=a['finish'],other_format_roles=alternate))
        if plan is not None: break
        # Same retry instruction and unchanged original multimodal input across groups.
        b['messages']=b['messages'][:2]+[dict(role='user',content=json.dumps(dict(
            instruction='Return the complete strategy plan in the assigned format. The original task is for solve. Preserve any valid decisions.',
            previous_output=a['text'],interface_error=error),ensure_ascii=False))]
    save(path,dict(id=sid,task=task,group=group,plan=plan,attempts=attempts))

def report(out):
    manifest=read(out/'manifest.json'); rows=[]
    for sid,task,_ in manifest['cases']:
        for g in GROUPS:
            p=out/'results'/g/(sid+'.json')
            if p.exists(): rows.append(read(p))
    groups={}
    for g in GROUPS:
        rr=[r for r in rows if r['group']==g]; routes=Counter(); by_task={}
        for r in rr:
            route=(','.join(r['plan']['optional_roles']) or 'none') if r['plan'] is not None else 'invalid'
            routes[route]+=1; by_task.setdefault(r['task'],Counter())[route]+=1
        groups[g]=dict(saved=len(rr),first=sum(r['plan'] is not None and len(r['attempts'])==1 for r in rr),
            first_valid_other_format=sum(r['attempts'][0].get('other_format_roles') is not None for r in rr),
            rescued=sum(r['plan'] is not None and len(r['attempts'])>1 for r in rr),routes=routes,by_task=by_task)
    summary=dict(expected=len(manifest['cases'])*4,saved=len(rows),groups=groups)
    save(out/'summary.json',summary); print(json.dumps(groups,indent=2))

@contextmanager
def lock(path):
    with path.open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'runs/v20/smoke48_r3')
    p.add_argument('--out',type=Path,default=ROOT/'runs/_routing_study/r3_48')
    p.add_argument('--gpus',type=gpu_list,default=gpu_list('0,1,2,3'))
    p.add_argument('--prepare-only',action='store_true'); p.add_argument('--report',action='store_true')
    a=p.parse_args()
    if a.report: report(a.out); return
    cfg=read(a.source/'config.json')['config']; arm=cfg['workflow_revision']['version']
    if arm not in ('v20','v22'): p.error('Unknown source version')
    sys.path.insert(0,str(ROOT/'frozen'/arm))
    cases=load_cases(a.source); provider=cfg['local_provider']
    a.out.mkdir(parents=True,exist_ok=True)
    with lock(a.out/'study.lock'):
        manifest=dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),arm=arm,
            provider=provider,prompts={g:prompt(g) for g in GROUPS},cases=[[s,t,digest(b)] for s,t,b in cases])
        path=a.out/'manifest.json'
        if path.exists() and read(path)!=manifest: raise ValueError('Study inputs changed; choose another --out')
        save(path,manifest)
        jobs=[(s,t,g,b) for s,t,b in cases for g in GROUPS if not (a.out/'results'/g/(s+'.json')).exists()]
        print(f'{len(cases)} source cases; {len(jobs)} remaining sample/group pairs',flush=True)
        if a.prepare_only or not jobs: return
        from gateway import Pool
        from tqdm import tqdm
        pool=Pool(a.gpus,provider,a.out/'logs')
        try:
            with ThreadPoolExecutor(len(a.gpus)) as ex:
                for f in tqdm(as_completed([ex.submit(run_job,j,a.out,pool.call) for j in jobs]),total=len(jobs),unit='pair'):
                    f.result()
        finally: pool.close()

if __name__=='__main__': main()
