"""Run unmodified Qwen v26 roles/controller with the local TabFlash provider."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'runtime'),str(HERE.parent)]
from launch import gpu_list, parser
from tool_loop_runtime import runner, transport
from run_checked import smoke_errors

def run(args,phase):
    cfg=json.loads((HERE/'runtime/experiment_qwen37.json').read_bytes())
    cfg['stream']=False
    cfg.update(timeout_seconds=7200,request_deadline_seconds=7200)
    cfg['experiment'].update(profile='TabFlash-4B',model_revision='merged',nominal_size_b=4,image_policy='TabFlash ordered dynamic patches in one global visual slot')
    for role,api in cfg['role_apis'].items():
        cfg['models'][role]='TabFlash-4B'
        api.update(endpoint=f'http://127.0.0.1:{args.port}/v1/chat/completions',key_env='TABFLASH_LOCAL_UNUSED_KEY',require_key=False,request_options={},model_revision='merged')
    provider=dict(model_path=str(args.model_path.resolve()),source_path=str(args.source_path.resolve()),seed=42,
                  max_dynamic_patch=12,drop_rate=0.3,drop_method='bottomk',q_cond_off=False,prune_norm_layer_idx=-1,
                  multi_image='ordered_patch_concat_global_pruning_v1',tools='schema_to_json_action_v1')
    if args.fallback:
        from tabflash_fallback import REVISION
        cfg['tabflash_fallback_revision']=REVISION
    continuous=args.schedule=='continuous'
    if continuous:
        cfg['strategy_controller']['batch_learning']['enabled']=False
        cfg['tabflash_schedule']='completion_order_v1'
    cfg['local_provider']=provider
    manifest=HERE/(phase+'.json');rows=json.loads(manifest.read_bytes())
    home=Path(os.environ['AGENT_CIRCLE_RUNS']);home.mkdir(parents=True,exist_ok=True)
    for r in rows:
        parts=PureWindowsPath(r['image']).parts
        r['image']=str(args.data_root.joinpath(*parts[parts.index('MMTab_eval')+1:]).resolve())
    source=home/(phase+'_source.json')
    if source.exists():
        if transport.read_json(source)!=rows:raise ValueError('Frozen inputs changed, choose another output root')
    else:transport.save_json(source,rows)
    name=('tabflash_v26_fallback_' if args.fallback else 'tabflash_v26_')+phase
    if continuous: name+='_continuous'
    if args.check_only:
        root,_,_=runner.prepare(cfg,name,source,len(rows))
        print(f'{phase}: {len(rows)} frozen requests prepared at {root}',flush=True)
        return 0
    from gateway import Pool,serve
    from gpu_slots import Router, use_gpu_slots
    from contextlib import ExitStack
    with ExitStack() as stack:
        if args.fallback:
            from tabflash_fallback import enabled
            stack.enter_context(enabled())
        pools=[]
        for gpu in args.gpus:
            pool=Pool([gpu],provider,home/'_logs'/(name if args.fallback or continuous else phase))
            stack.callback(pool.close)
            pools.append(pool)
        server=serve(Router(pools),args.port)
        stack.callback(server.server_close)
        stack.callback(server.shutdown)
        stack.enter_context(use_gpu_slots(runner,transport,args.gpus))
        initialize=None
        if continuous:
            from async_learning import installed
            initialize=stack.enter_context(installed(runner, cfg['strategy_controller']['batch_learning']['size']))
        mode='continuous queue, publish every 10 completions' if continuous else 'shared v26 batch size 10'
        print(f'GPU sample slots: {args.gpus}; one sample per GPU; {mode}',flush=True)
        code=runner.run(cfg,name,source,len(rows),initialize=initialize)
    if phase=='smoke':
        errors=smoke_errors(rows,runner.run_root(name))
        if errors:
            print('Smoke execution/maintenance incomplete:',*errors,sep='\n');return 1
    return code or 0

def main():
    defaults=parser().parse_args([])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('both','smoke','evaluation'),default='both')
    p.add_argument('--gpus',type=gpu_list,default=gpu_list('0,1,2,3'));p.add_argument('--port',type=int,default=18726)
    for k in ('data_root','source_path','model_path'):
        p.add_argument('--'+k.replace('_','-'),type=Path,default=Path(getattr(defaults,k)))
    p.add_argument('--out',type=Path,default=HERE.parent/'runs/native_v26')
    p.add_argument('--schedule',choices=('continuous','batch'),default='continuous')
    p.add_argument('--fallback',action='store_true',help='TabFlash only: recover string control characters and retain eligible unchecked answers')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args();os.environ['AGENT_CIRCLE_RUNS']=str(args.out.resolve())
    for phase in (('smoke','evaluation') if args.phase=='both' else (args.phase,)):
        rc=run(args,phase)
        if rc:return rc
    return 0
if __name__=='__main__': raise SystemExit(main())
