"""Freeze remaining IDs once, run fixed GPU groups across shared-storage hosts."""
import argparse, json, os, time
from pathlib import Path
from contextlib import contextmanager
from evaluate import read, save, digest
ROOT=Path(__file__).resolve().parent
ASSIGNMENTS={"machine1":["0,1"], "machine2":["0,1","2,3"]}

def source_hashes():
    files=[ROOT/n for n in ("distributed.py","evaluate.py","baseline_io.py","normalization.py","shard_runner.py","runtime_ui.py")]
    files+=sorted((ROOT/"official").glob("*.py"))
    return {str(p.relative_to(ROOT)):digest(p.read_bytes().replace(b"\r\n",b"\n")) for p in files}

@contextmanager
def lock(path, shared=False):
    import fcntl
    with path.open('a+') as f:
        try:fcntl.flock(f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(f"Another run holds lock: {path}") from None
        yield

def result_path(out,row):return out/'samples'/(digest(row['id'].encode())+'.json')

def successful(out,row):
    p=result_path(out,row)
    if not p.exists():return False
    record=read(p)
    if record.get('id')!=row['id']:raise ValueError(f"Wrong sample ID: {p}")
    return record.get('status')=='ok' and isinstance(record.get('answer'),str) and bool(record['answer'].strip())

def partition(rows,out):
    ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate IDs')
    completed=[];pending=[]
    for row in rows:
        (completed if successful(out,row) else pending).append(row['id'])
    return completed,[pending[i::3] for i in range(3)]

def load_plan(out):
    plan=read(out/'distributed_plan.json');manifest=read(out/'manifest.json')
    if digest((out/'manifest.json').read_bytes())!=plan['manifest_sha256']:raise ValueError('Original manifest changed')
    if source_hashes()!=plan['sources']:raise ValueError('Code differs from frozen plan; synchronize the same version on both machines')
    ids=[r['id'] for r in manifest['rows']]
    assigned=plan['completed_ids']+sum(plan['shards'],[])
    if len(assigned)!=len(set(assigned)) or set(assigned)!=set(ids):raise ValueError('Invalid partition')
    return plan,manifest

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['plan','run','finalize'])
    ap.add_argument('--run',type=Path,default=ROOT/'qwen3-vl-32b/outputs/full')
    ap.add_argument('--machine',choices=list(ASSIGNMENTS))
    a=ap.parse_args();out=a.run.resolve()
    if not (out/'manifest.json').is_file():raise ValueError('Existing full run manifest required')
    with lock(out/'.lock',shared=a.action=='run'):
        if a.action=='plan':
            target=out/'distributed_plan.json'
            if target.exists():
                plan,_=load_plan(out)
                print('Existing plan retained:',[len(x) for x in plan['shards']]);return
            manifest=read(out/'manifest.json')
            if manifest['mode']!='full':raise ValueError('Expected full run')
            cfg=manifest['config']
            if cfg.get('tensor_parallel_size')!=2:raise ValueError('Expected TP=2 configuration')
            completed,shards=partition(manifest['rows'],out)
            plan={'manifest_sha256':digest((out/'manifest.json').read_bytes()),'sources':source_hashes(),
                  'completed_ids':completed,'shards':shards,'assignments':ASSIGNMENTS,'created_ns':time.time_ns()}
            save(target,plan)
            print('Already completed:',len(completed))
            for i,ids in enumerate(shards):print(f'Shard {i}: {len(ids)} remaining samples')
            print('Plan saved:',target);return
        plan,manifest=load_plan(out)
        if a.action=='run':
            if not a.machine:ap.error('--machine required')
            cfg=manifest['config']
            if digest((Path(cfg['data_root'])/cfg['annotation']).read_bytes())!=manifest['annotation_sha256']:
                raise ValueError('Annotation differs from original run')
            with lock(out/('.'+a.machine+'.lock')):
                mapping={r['id']:r for r in manifest['rows']}
                indices=[0] if a.machine=='machine1' else [1,2]
                # Interleave the two fixed lists so the existing local dispatcher
                # reconstructs exactly shard 1 on GPUs 0,1 and shard 2 on GPUs 2,3.
                lists=[[mapping[sid] for sid in plan['shards'][i]] for i in indices]
                rows=[part[j] for j in range(max(map(len,lists),default=0)) for part in lists if j<len(part)]
                pending=[r for r in rows if not successful(out,r)]
                for row in pending:
                    p=result_path(out,row)
                    if p.exists():save(out/'previous_attempts'/(p.stem+'_'+str(time.time_ns())+'.json'),read(p))
                cfg=dict(manifest['config'],gpu_groups=ASSIGNMENTS[a.machine])
                print(a.machine,'global shards:',indices,'pending:',len(pending),flush=True)
                if pending:
                    from shard_runner import run_shards
                    run_shards(cfg,rows,pending,out,out.parent.parent/'logs',a.machine)
                save(out/(a.machine+'_status.json'),{'complete':all(successful(out,r) for r in rows),'total':len(rows),'updated_ns':time.time_ns()})
            return
        # Exclusive run lock ensures both hosts have exited before final export.
        records=[]
        for row in manifest['rows']:
            p=result_path(out,row)
            if not p.exists():raise ValueError('Missing final result: '+row['id'])
            record=read(p)
            if record.get('id')!=row['id']:raise ValueError('Result ID mismatch')
            records.append(record)
        tmp=out/'predictions.jsonl.tmp'
        with tmp.open('w',encoding='utf-8') as f:
            for r in records:f.write(json.dumps({'question_id':r['id'],'text':r.get('answer','') if r['status']=='ok' else '', 'status':r['status']},ensure_ascii=False)+'\n')
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,out/'predictions.jsonl')
        summary={'total':len(records),'ok':sum(r['status']=='ok' for r in records),'errors':sum(r['status']!='ok' for r in records),
                 'truncated':sum(r.get('finish_reason')=='length' for r in records)}
        save(out/'summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
