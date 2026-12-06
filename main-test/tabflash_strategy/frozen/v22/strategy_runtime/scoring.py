"""Run a frozen offline scorer against registered predictions, away from role context."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile

from .storage import digest, immutable_json, read
from .validation import file_hash, finite, evaluation_groups, validate_aggregates


def collect_registered(store, registration_id):
    registration=store.get('registrations',registration_id)
    protocol=store.get('protocols',registration['protocol_id'])
    root=Path(registration['run_root'])
    for name,field in [('config.json','config_file_sha256'),('selected.json','selected_file_sha256'),
                       ('prompts_snapshot.json','prompts_file_sha256')]:
        if file_hash(root/name)!=registration[field]:
            raise ValueError('Registered run changed: '+name)
    predictions=[]; costs={}; artifacts={}; issues=[]
    for sid in sorted(protocol['sample_classes']):
        folder=root/'samples'/sid
        result_path=folder/'result.json'
        if not result_path.is_file():
            raise ValueError('Run has unfinished samples; retain explicit failure results before scoring: '+sid)
        result=read(result_path)
        if result.get('id')!=sid or not isinstance(result.get('answer'),str):
            raise ValueError('Malformed result: '+sid)
        if datetime.fromisoformat(result['completed_at'])<datetime.fromisoformat(registration['registered_at']):
            raise ValueError('Result predates evaluation registration')
        prediction={k:result[k] for k in ('id','answer','execution_status')}
        predictions.append(prediction)
        artifacts[str(result_path)]=file_hash(result_path)
        attempts=list((folder/'attempts').glob('*.json'))
        calls,tokens=0,0
        seen=set()
        for path in attempts:
            record=read(path)
            attempt_id=record.get('attempt_id',path.stem)
            if attempt_id in seen:
                raise ValueError('Duplicate attempt identity in cost records')
            seen.add(attempt_id);calls+=1
            usage=record.get('raw_response',{}).get('usage',{})
            total=usage.get('total_tokens')
            if type(total) is not int or total<0:
                issues.append('unknown_token_cost:'+sid+':'+attempt_id)
            else:tokens+=total
            artifacts[str(path)]=file_hash(path)
        # Transport retries are extra API attempts; unknown billed usage must not become zero cost.
        events=folder/'evidence'/'events'
        wire_calls=0
        for path in events.glob('*.json'):
            event=read(path)
            if event['kind']=='wire_request':wire_calls+=1
            if event['kind']=='wire_failure':issues.append('unknown_transport_cost:'+sid+':'+event['event_id'])
        if wire_calls:calls=wire_calls
        if not attempts and result['execution_status'] in ('completed','model_fallback','tool_limited'):
            issues.append('missing_attempt_cost:'+sid)
        costs[sid]={'calls':calls,'tokens':tokens}
    return registration,protocol,predictions,costs,artifacts,issues


def score_registered(store, registration_id, scorer, references, *, timeout_seconds=300):
    registration,protocol,predictions,costs,artifacts,issues=collect_registered(store,registration_id)
    scorer=Path(scorer).resolve();references=Path(references).resolve()
    if file_hash(scorer)!=protocol['evaluator_sha256']:
        raise ValueError('Scoring code differs from frozen protocol')
    reference_hash=file_hash(references)
    if reference_hash!=protocol['references_sha256']:
        raise ValueError('Scoring references differ from frozen protocol')
    work=store.root/'scoring_work';work.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        folder=Path(temporary)
        input_path=folder/'predictions.json';output=folder/'scores.json'
        scoring_predictions=[dict(p,answer=p['answer'] if p['execution_status'] in ('completed','model_fallback','tool_limited') else '') for p in predictions]
        immutable_json(input_path,scoring_predictions)
        command=[sys.executable,'-X','utf8',str(scorer),'--predictions',str(input_path),
                 '--references',str(references),'--output',str(output)]
        split=store.get('splits',protocol['split_id'])
        if protocol.get('aggregate_metrics'):
            groups_path=folder/'groups.json'
            groups=[{'task':task,'subset':subset,'sample_ids':ids,'metrics':list(protocol['aggregate_metrics'].get(task,{}))}
                    for (task,subset),ids in evaluation_groups(protocol,split).items() if task in protocol['aggregate_metrics']]
            immutable_json(groups_path,groups)
            command+=['--groups',str(groups_path)]
        completed=subprocess.run(command,cwd=folder,capture_output=True,text=True,encoding='utf-8',
                                 timeout=timeout_seconds,check=True)
        scored=read(output)
        aggregates=[]
        if isinstance(scored,dict):
            if set(scored)!={'rows','aggregates'}:raise ValueError('Invalid structured scorer response')
            aggregates=scored['aggregates'];scored=scored['rows']
        validate_aggregates(protocol,split,aggregates)
        if not isinstance(scored,list) or len({r['id'] for r in scored})!=len(scored) or {r['id'] for r in scored}!=set(protocol['sample_classes']):
            raise ValueError('Scorer must retain every selected sample ID exactly once')
        scores={r['id']:r for r in scored}
    if file_hash(scorer)!=protocol['evaluator_sha256'] or file_hash(references)!=reference_hash:
        raise ValueError('Scorer or references changed during evaluation')
    if any(file_hash(path)!=value for path,value in artifacts.items()):
        raise ValueError('Run artifacts changed during scoring')
    tasks={r['id']:r['task_type'] for r in store.get('splits',protocol['split_id'])['samples']}
    rows=[]
    for prediction in predictions:
        sid=prediction['id'];score=scores[sid]
        if set(score)!={'id','score','metric'} or score['metric']!=protocol['metrics'][tasks[sid]]['name']:
            raise ValueError('Scorer metric differs from protocol')
        if score['score'] is not None:
            finite(score['score'],'score',0)
            if score['score']>1:raise ValueError('Scorer must explicitly normalize to [0,1]')
        rows.append({'id':sid,'score':score['score'],'answer_nonempty':bool(prediction['answer'].strip()),
                     'execution_status':prediction['execution_status'],'prediction_sha256':digest(prediction),**costs[sid]})
    record={'registration_id':registration_id,'protocol_id':registration['protocol_id'],'arm':registration['arm'],
            'evaluator_sha256':protocol['evaluator_sha256'],'references_sha256':reference_hash,
            'predictions':predictions,'rows':rows,'artifacts':artifacts,'cost_issues':issues,
            'aggregates':aggregates,'scoring_predictions_sha256':digest(scoring_predictions),
            'scorer_stdout_sha256':digest(completed.stdout),'scorer_stderr_sha256':digest(completed.stderr)}
    key=digest(record)
    immutable_json(store.root/'scorings'/(key+'.json'),record)
    return key,record


def evaluate_registered(store, protocol_id, control_scoring, candidate_scoring, maintenance_cost):
    protocol=store.get('protocols',protocol_id)
    scored={arm:store.get('scorings',key) for arm,key in [('control',control_scoring),('candidate',candidate_scoring)]}
    if scored['control']['references_sha256']!=scored['candidate']['references_sha256']:
        raise ValueError('Paired arms must use the same scoring references')
    pair={'protocol_id':protocol_id,'evaluator_sha256':protocol['evaluator_sha256'],
          'provenance':{'control_scoring':control_scoring,'candidate_scoring':candidate_scoring},
          'maintenance_cost':maintenance_cost}
    cost_issues=[]
    for arm,record in scored.items():
        if record['protocol_id']!=protocol_id or record['arm']!=arm:
            raise ValueError('Scoring registration belongs to another protocol or arm')
        # Verify current run evidence, and ensure scoring still refers to the same predictions/costs.
        _,_,predictions,costs,artifacts,issues=collect_registered(store,record['registration_id'])
        if predictions!=record['predictions'] or artifacts!=record['artifacts']:
            raise ValueError('Scored run evidence changed')
        if any({k:r[k] for k in ('calls','tokens')}!=costs[r['id']] for r in record['rows']) or issues!=record['cost_issues']:
            raise ValueError('Scored cost evidence changed')
        cost_issues.extend(arm+':'+i for i in issues)
        pair[arm]={'config_sha256':protocol['config_sha256'],'snapshot_id':protocol[arm+'_snapshot'],
                   'rows':record['rows'],'run_ref':record['registration_id'],'aggregates':record.get('aggregates',[])}
    _,report=store.evaluate(protocol_id,pair)
    report['cost_issues']=cost_issues
    report['release_eligible']=report['passes_numeric_gate'] and not cost_issues
    report['release_blocker']=None if report['release_eligible'] else 'Numeric or complete-cost requirements not met'
    report['bound_scorings']={'control':control_scoring,'candidate':candidate_scoring}
    report['maintenance_cost_source']='explicit_batch_allocation; must be reconciled with maintenance receipts before automated maintenance release'
    key=digest(report)
    immutable_json(store.root/'reports'/(key+'.json'),report)
    return key,report
