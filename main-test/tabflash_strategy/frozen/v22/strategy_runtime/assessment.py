"""Independently score pre-rework and final generation answers for case selection."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

from .storage import digest, immutable_json, read
from .validation import file_hash, finite


def assess_generation(store, split_id, sample_dirs, scorer, references, metrics, *, timeout_seconds=300):
    split=store.get('splits',split_id)
    generation={r['id']:r for r in split['samples'] if r['partition']=='generation'}
    scorer=Path(scorer).resolve();references=Path(references).resolve()
    scorer_sha=file_hash(scorer);reference_sha=file_hash(references)
    for task,metric in metrics.items():
        if set(metric)!={'name','correct_at'} or not isinstance(metric['name'],str):raise ValueError('Invalid assessment metric')
        finite(metric['correct_at'],'correct_at',0)
        if metric['correct_at']>1:raise ValueError('Assessment correctness threshold must be in [0,1]')
    predictions={'before':[],'after':[]};availability={};files={};tasks={}
    for directory in sample_dirs:
        folder=Path(directory).resolve();result=read(folder/'result.json');sid=result['id']
        if sid not in generation or sid in tasks:raise ValueError('Assessment requires unique generation sample IDs')
        selected=read(folder.parent.parent/'selected.json')
        row=next((r for r in selected if r['id']==sid),None)
        if not row or row['image_sha256']!=generation[sid]['image_sha256'] or row['task_type']!=generation[sid]['task_type']:
            raise ValueError('Generation sample identity differs from split')
        if row['task_type'] not in metrics:raise ValueError('Missing task-specific assessment metric')
        tasks[sid]=row['task_type'];files[str(folder/'result.json')]=file_hash(folder/'result.json')
        files[str(folder.parent.parent/'selected.json')]=file_hash(folder.parent.parent/'selected.json')
        before=folder/'r00_candidate.json'
        availability[sid]=before.is_file()
        initial=read(before)['candidate'] if before.is_file() else {'answer':''}
        if before.is_file():files[str(before)]=file_hash(before)
        if not isinstance(initial.get('answer'),str) or not isinstance(result.get('answer'),str):raise ValueError('Invalid answer type')
        predictions['before'].append({'id':sid,'answer':initial['answer'],'execution_status':'completed' if before.is_file() else 'missing_initial_candidate'})
        predictions['after'].append({'id':sid,'answer':result['answer'],'execution_status':result['execution_status']})
    if not tasks:raise ValueError('No generation samples to assess')
    manifest={'schema':'generation_assessment_input_v1','split_id':split_id,'evaluator_sha256':scorer_sha,
              'references_sha256':reference_sha,'metrics':metrics,'predictions':predictions,'source_files':files}
    input_id=digest(manifest)
    immutable_json(store.root/'assessment_inputs'/(input_id+'.json'),manifest)
    work=store.root/'assessment_work';work.mkdir(parents=True,exist_ok=True)
    scores={}
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        folder=Path(temporary)
        for phase,rows in predictions.items():
            path=folder/(phase+'.json');output=folder/(phase+'_scores.json')
            immutable_json(path,rows)
            subprocess.run([sys.executable,'-X','utf8',str(scorer),'--predictions',str(path),'--references',str(references),
                            '--output',str(output)],cwd=folder,capture_output=True,text=True,encoding='utf-8',check=True,timeout=timeout_seconds)
            values=read(output)
            if not isinstance(values,list) or len(values)!=len(tasks) or {r['id'] for r in values}!=set(tasks):
                raise ValueError('Assessment scorer must preserve every sample exactly once')
            scores[phase]={}
            for value in values:
                if set(value)!={'id','score','metric'} or value['metric']!=metrics[tasks[value['id']]]['name']:
                    raise ValueError('Assessment scorer metric differs from declared rule')
                finite(value['score'],'score',0)
                if value['score']>1:raise ValueError('Assessment scores must be normalized to [0,1]')
                scores[phase][value['id']]=value['score']
    if file_hash(scorer)!=scorer_sha or file_hash(references)!=reference_sha or any(file_hash(p)!=sha for p,sha in files.items()):
        raise ValueError('Assessment sources changed during scoring')
    answers={phase:{r['id']:r for r in rows} for phase,rows in predictions.items()}
    cases={}
    for sid in tasks:
        usable={phase:bool(answers[phase][sid]['answer'].strip()) and answers[phase][sid]['execution_status'] in ('completed','model_fallback','tool_limited') for phase in answers}
        normalized={phase:scores[phase][sid] if usable[phase] else 0 for phase in scores}
        before_correct=(usable['before'] and normalized['before']>=metrics[tasks[sid]]['correct_at']) if availability[sid] else None
        after_correct=usable['after'] and normalized['after']>=metrics[tasks[sid]]['correct_at']
        category=('unknown_before' if before_correct is None else 'successful_repair' if not before_correct and after_correct
                  else 'harmful_change' if before_correct and not after_correct else 'normal_success' if after_correct else 'persistent_failure')
        cases[sid]={'before_available':availability[sid],'before_score':normalized['before'] if availability[sid] else None,
                    'after_score':normalized['after'],'before_correct':before_correct,'after_correct':after_correct,
                    'category':category,'metric':metrics[tasks[sid]]['name'],
                    'correct_at':metrics[tasks[sid]]['correct_at']}
    result={'schema':'generation_assessment_v1','input_id':input_id,'split_id':split_id,'cases':cases,
            'source_files':files,'evaluator_sha256':scorer_sha,'references_sha256':reference_sha,
            'note':'Independent before/final scores identify changes; they do not establish causal attribution.'}
    key=digest(result);immutable_json(store.root/'assessments'/(key+'.json'),result)
    return key,result


def verify_assessment(store, assessment_id, split_id):
    record=store.get('assessments',assessment_id)
    if record['split_id']!=split_id:raise ValueError('Assessment belongs to a different split')
    store.get('assessment_inputs',record['input_id'])
    if any(file_hash(p)!=sha for p,sha in record['source_files'].items()):raise ValueError('Independently assessed source changed')
    return record
