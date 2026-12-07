"""Paired, single-turn checker experiment. Run from the TabFlash environment."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import config, read, save
from launch import parser as main_parser, gpu_list

GROUPS = ('long_old', 'short_old', 'long_items', 'short_items')
SHORT = ('Check every target in the question against what the candidate actually gives and the original image. '
         'Use supplied evidence and coordinates cautiously. Identify missing or conflicting values and their locations. '
         'Do not substitute your own corrected answer. If evidence is unreadable, say so.')
ITEMS = ('Return one JSON object with status (passed, needs_revision, or uncertain) and items (one per requested target). '
         'Each item has target, candidate, observed, location (strings or null for missing/unreadable values), '
         'and judgment (match, mismatch, missing, or unreadable). Pass only if every target matches.')

def hashval(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def prompt(original, group):
    # Partition only the known R2 template. Fail visibly on a changed interface.
    lines = original.splitlines(keepends=True)
    fmt = ('Return one JSON object', 'For passed, issues', 'In checked_facts', 'No Markdown', 'Repair the actual faulty', 'For every final status')
    if any(sum(line.startswith(prefix) for line in lines) != 1 for prefix in fmt):
        raise ValueError('Unexpected checker template; inspect the source run before replay')
    if group == 'long_old':
        return original
    fields = ''.join(x for x in lines if x.startswith(fmt))
    duties = ''.join(x for x in lines if not x.startswith(fmt))
    if group.startswith('short'):
        duties = SHORT
    return duties.strip() + '\n' + (fields.strip() if group.endswith('old') else ITEMS)

def unique(pairs):
    d = {}
    for k,v in pairs:
        if k in d:
            raise ValueError('Duplicate key: ' + k)
        d[k] = v
    return d

def evaluate(text, group, expected_targets=None):
    from tool_loop_runtime.adaptive_protocol import errors
    try:
        stripped = text.strip()
        fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', stripped, re.I | re.S)
        obj = json.loads(fence.group(1) if fence else stripped, object_pairs_hook=unique)
        if not isinstance(obj, dict) or obj.get('status') not in ('passed','needs_revision','uncertain'):
            raise ValueError('Missing final verdict')
        if group.endswith('old'):
            problems = errors('adaptive_check_evidence', obj)
            if obj.get('action') or problems:
                raise ValueError(str(problems or 'Tool request instead of verdict'))
        else:
            rows = obj.get('items')
            if not isinstance(rows,list) or not rows:
                raise ValueError('Missing comparison items')
            for r in rows:
                if not isinstance(r,dict) or not isinstance(r.get('target'),str) or not r['target'].strip():
                    raise ValueError('Missing comparison target')
                if any(k not in r or (r[k] is not None and not isinstance(r[k],str)) for k in ('candidate','observed','location')):
                    raise ValueError('Invalid comparison fields')
                if r.get('judgment') not in ('match','mismatch','missing','unreadable'):
                    raise ValueError('Invalid item judgment')
        flags = []
        if group.endswith('items') and obj['status']=='passed':
            if any(r['judgment']!='match' or any(not r[k] for k in ('candidate','observed','location')) for r in rows):
                flags.append('passed_with_missing_or_nonmatching_evidence')
            if expected_targets and len({r['target'].strip() for r in rows}) != expected_targets:
                flags.append('target_count_mismatch')
        return dict(verdict=obj['status'], flags=flags)
    except (ValueError, TypeError, KeyError) as exc:
        return dict(verdict='invalid', error=str(exc))

def controls(raw, question):
    # Only label a pair when the reference explicitly covers the requested cells.
    obj = raw
    for _ in range(3):
        if isinstance(obj,str):
            try:
                obj = json.loads(obj)
            except ValueError:
                try: obj = ast.literal_eval(obj)
                except (ValueError,SyntaxError):
                    try:
                        obj = [ast.literal_eval(fragment) for fragment in re.findall(r'\{[^{}]*\}',obj)]
                    except (ValueError,SyntaxError):
                        return None
        elif isinstance(obj,dict) and 'answer' in obj: obj=obj['answer']
        else: break
    if isinstance(obj,tuple): obj=list(obj)
    if not isinstance(obj,list) or len(obj)<2 or not all(isinstance(x,dict) and {'row_id','column_id','cell_value'} <= x.keys() for x in obj):
        return None
    coords = [(str(x['row_id']),str(x['column_id'])) for x in obj]
    wanted = re.findall(r'\brow\s+(\d+)\s+and\s+column\s+(\d+)',question,re.I)
    if len(set(coords))!=len(coords) or Counter(coords)!=Counter(wanted): return None
    return obj

def cases(args):
    from strategy_runtime.trace_store import TraceStore
    refs={r['item_id']:r for r in read(args.annotation)}
    result=[]; skips=Counter()
    for row in read(args.source/'selected.json'):
        sid=row['id']
        if row['task_type']!='TCE': continue
        folder=args.source/'samples'/sid
        attempts=[read(p) for p in sorted((folder/'attempts').glob('r00_check_00_*.json'))]
        attempts=[x for x in attempts if x['protocol'].get('format_retry_index')==0]
        if not attempts: skips['no_first_check']+=1; continue
        body=TraceStore(folder).request(sorted(attempts,key=lambda x:x['time'])[0]['request_ref'])
        if len(body['messages'])!=2 or body.get('tools'):
            skips['not_final_two_message_request']+=1; continue
        chunks=body['messages'][1]['content']
        chunks_text=[i for i,x in enumerate(chunks) if x['type']=='text']
        if len(chunks_text)!=1: raise ValueError('Unexpected content')
        ix=chunks_text[0];ctx=json.loads(chunks[ix]['text'])
        gold=refs[sid]
        if gold['input']!=ctx['task']: raise ValueError('Annotation question mismatch: '+sid)
        pair=controls(gold['output'],ctx['task'])
        result.append((sid,'original',None,body))
        if pair:
            for kind,answer in [('correct',pair),('omission',pair[:-1])]:
                b=deepcopy(body); c=deepcopy(ctx)
                c['candidate']['answer']=json.dumps(answer,ensure_ascii=False)
                b['messages'][1]['content'][ix]['text']=json.dumps(c,ensure_ascii=False)
                result.append((sid,kind,len(pair),b))
        else: skips['unpaired_reference']+=1
        if sum(x[1]=='original' for x in result)>=args.limit:break
    print('Selection:',dict(Counter(x[1] for x in result)),'skips:',dict(skips),flush=True)
    if not any(x[1]=='correct' for x in result):
        raise ValueError('No labeled pairs. Inspect annotation output representation before running.')
    return result

def summarize(records):
    summary={}
    for group in GROUPS:
        stats={}
        for kind in ('correct','omission','original'):
            subset=[x for x in records if x['group']==group and x['kind']==kind]
            counts=Counter(x['verdict'] for x in subset)
            stats[kind]=dict(total=len(subset),verdicts=dict(counts),format_failures=counts['invalid'],
                             flagged=sum(bool(x.get('flags')) for x in subset))
            if kind!='original':
                n=counts['passed' if kind=='omission' else 'needs_revision']
                stats[kind].update(error_type='false_accept' if kind=='omission' else 'false_reject',
                                   count=n,rate_over_all=n/len(subset) if subset else None)
        summary[group]=stats
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT/'runs/v20/smoke48_r2')
    p.add_argument('--version',choices=('v20','v22'),default='v20')
    p.add_argument('--annotation',type=Path,default=Path('/nc1test1/lwj/data/MMTab_eval/MMTab-eval_test_data_49K.json'))
    p.add_argument('--out',type=Path,default=ROOT/'runs/_checker_study/v20_r2')
    p.add_argument('--gpus',type=gpu_list,default=['0','1'])
    p.add_argument('--limit',type=int,default=10)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--report',action='store_true')
    a=p.parse_args();sys.path.insert(0,str(ROOT/'frozen'/a.version))
    if a.report:
        records=[read(x) for x in sorted((a.out/'results').glob('*.json'))]
        if not records: p.error('No results in --out')
        planned=read(a.out/'manifest.json')['jobs']
        summary=dict(planned=len(planned), saved=len(records), complete=len(planned)==len(records), groups=summarize(records));save(a.out/'summary.json',summary);print(json.dumps(summary,indent=2));return
    if a.limit<=0:p.error('Positive --limit required')
    old=read(a.source/'config.json')['config']
    if old['workflow_revision']['version']!=a.version:p.error('--source and --version disagree')
    dataset=cases(a); jobs=[]
    for sid,kind,n,body in dataset:
        for group in GROUPS:
            b=deepcopy(body);b['messages'][0]['content']=prompt(b['messages'][0]['content'],group)
            jobs.append((sid,kind,n,group,b))
    aa=vars(main_parser().parse_args([]));aa.update(arm=a.version,model_path=old['local_provider']['model_path'],source_path=old['local_provider']['source_path'])
    cfg=config(aa)['local_provider']
    manifest=dict(script=hashval(Path(__file__).read_text(encoding='utf8')),provider=cfg,
                  jobs=[[s,k,n,g,hashval(b)] for s,k,n,g,b in jobs])
    a.out.mkdir(parents=True,exist_ok=True)
    lock=a.out/'study.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        mp=a.out/'manifest.json'
        if mp.exists() and read(mp)!=manifest:raise ValueError('Study identity changed; choose new --out')
        save(mp,manifest)
        def target(j):return a.out/'results'/('%s_%s_%s.json'%(j[0],j[1],j[3]))
        pending=[j for j in jobs if not target(j).exists()]
        print(len(jobs),'requests;',len(pending),'pending',flush=True)
        if a.prepare_only or not pending:return
        from gateway import Pool
        from tqdm import tqdm
        pool=Pool(a.gpus,cfg,a.out/'logs')
        try:
            def run(j):
                sid,kind,n,group,b=j
                response=pool.call(b);text=response['choices'][0]['message']['content']
                rec=dict(id=sid,kind=kind,group=group,response=response,request_sha256=hashval(b),**evaluate(text,group,n))
                save(target(j),rec)
            with ThreadPoolExecutor(len(a.gpus)) as ex:
                for _ in tqdm(ex.map(run,pending),total=len(pending),unit='call'):pass
        finally:pool.close()
    finally:lock.unlink()

if __name__=='__main__': main()
