"""Grouped partitions and immutable, full-denominator paired evaluation.

Scores come from a separately identified evaluator. This module never supplies gold
answers to execution, and does not replace benchmark-specific scoring rules.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from .storage import digest, immutable_json, read, safe_id, native_path


def file_hash(path):
    return hashlib.sha256(Path(native_path(path)).read_bytes()).hexdigest()


def comparison_identity(snapshot):
    """All runtime/code/source changes except the declared strategy treatment are confounds."""
    config={k:v for k,v in snapshot['config'].items() if k != 'strategy'}
    return digest({'config':config,'implementation':snapshot['implementation_sha256'],
                   'selected':snapshot['selected_sha256'],'workflow':snapshot['workflow']})


def selected_identity(rows):
    # Match the existing runner's frozen selected_sha256 representation.
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


def evaluation_groups(protocol, split):
    tasks={row['id']:row['task_type'] for row in split['samples']}
    groups=defaultdict(list)
    for sid,subset in sorted(protocol['sample_classes'].items()):
        groups[tasks[sid],'all'].append(sid)
        groups[tasks[sid],subset].append(sid)
    return groups


def validate_aggregates(protocol, split, values):
    specs=protocol.get('aggregate_metrics',{})
    groups=evaluation_groups(protocol,split)
    expected={(task,subset,name):set(ids) for (task,subset),ids in groups.items()
              for name in specs.get(task,{})}
    if not isinstance(values,list):raise ValueError('Aggregate scores must be a list')
    actual={}
    for item in values:
        if set(item)!={'task','subset','metric','score','sample_ids'}:raise ValueError('Invalid aggregate score fields')
        key=item['task'],item['subset'],item['metric']
        if key in actual or key not in expected:raise ValueError('Duplicate or unplanned aggregate metric')
        if not isinstance(item['sample_ids'],list) or len(item['sample_ids'])!=len(expected[key]) or set(item['sample_ids'])!=expected[key]:
            raise ValueError('Aggregate denominator differs from planned sample group')
        finite(item['score'],'aggregate score',0)
        if item['score']>1:raise ValueError('Aggregate scores must be explicitly normalized to [0,1]')
        actual[key]=item['score']
    if set(actual)!=set(expected):raise ValueError('Missing aggregate metrics or applicability subsets')
    return actual


def finite(value, name, minimum=None):
    if type(value) not in (float, int) or not math.isfinite(value) or (minimum is not None and value < minimum):
        raise ValueError('Invalid finite number: ' + name)
    return value


def grouped_split(rows, *, seed, fractions):
    """Union shared image/source identities before deterministic group assignment."""
    names = ('generation', 'validation', 'test')
    if set(fractions) != set(names):
        raise ValueError('Require generation, validation and test fractions')
    for key, value in fractions.items():
        finite(value, key, 0)
    if abs(sum(fractions.values())-1) > 1e-9 or any(v == 0 for v in fractions.values()):
        raise ValueError('Positive split fractions must sum to one')
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('Empty or duplicate sample IDs')
    parents = {sid:sid for sid in ids}
    def find(sid):
        while parents[sid] != sid:
            parents[sid] = parents[parents[sid]]
            sid = parents[sid]
        return sid
    seen = {}
    for row in rows:
        safe_id(row['id'])
        if not isinstance(row.get('image_sha256'), str) or len(row['image_sha256']) != 64:
            raise ValueError('Image SHA-256 required for every row')
        keys = [('image',row['image_sha256'])]
        if row.get('source_group'):
            keys.append(('source',str(row['source_group'])))
        for key in keys:
            if key in seen:
                a,b=find(row['id']),find(seen[key])
                parents[max(a,b)] = min(a,b)
            seen[key]=row['id']
    groups = defaultdict(list)
    for sid in ids:
        groups[find(sid)].append(sid)
    assignments = {}
    for members in groups.values():
        gid = digest(sorted(members))
        value = int(digest({'seed':str(seed),'group':gid})[:16],16)/(2**64)
        part = names[-1]
        cumulative = 0
        for name in names:
            cumulative += fractions[name]
            if value < cumulative:
                part=name
                break
        for sid in members:
            assignments[sid]=(gid,part)
    projected = [{'id':r['id'],'image_sha256':r['image_sha256'],
                  'source_group':r.get('source_group'), 'task_type':r['task_type'],
                  'group_id':assignments[r['id']][0],'partition':assignments[r['id']][1]}
                 for r in sorted(rows,key=lambda r:r['id'])]
    return {'schema':'grouped_split_v1','seed':str(seed),'fractions':fractions,'samples':projected}


def validate_split(split):
    samples=split['samples']
    if not samples or len({r['id'] for r in samples}) != len(samples):
        raise ValueError('Invalid split sample IDs')
    seen={}
    for row in samples:
        if row['partition'] not in ('generation','validation','test'):
            raise ValueError('Invalid partition')
        for key in [('image',row['image_sha256']),('group',row['group_id'])] + (
                [('source',row['source_group'])] if row.get('source_group') else []):
            if key in seen and seen[key] != row['partition']:
                raise ValueError('Image/source group leaked across partitions')
            seen[key]=row['partition']


class EvaluationStore:
    def __init__(self, root):
        self.root=Path(root)

    def put_split(self, split):
        validate_split(split)
        key=digest(split)
        immutable_json(self.root/'splits'/(key+'.json'),split)
        return key

    def get(self, kind, key):
        if kind not in ('splits','protocols','reports','pairs','registrations','scorings','assessments','assessment_inputs'):
            raise ValueError('Unknown evaluation record kind')
        value=read(self.root/kind/(safe_id(key)+'.json'))
        if digest(value)!=key:
            raise ValueError('Evaluation evidence hash mismatch')
        return value

    def register_run(self, protocol_id, arm, run_root):
        """Call after prepare and before any sample execution; old runs cannot be retrofitted."""
        if arm not in ('control','candidate'):
            raise ValueError('Unknown evaluation arm')
        protocol=self.get('protocols',protocol_id)
        root=Path(run_root).resolve()
        snapshot=read(root/'config.json')
        selected=read(root/'selected.json')
        if selected_identity(selected)!=snapshot['selected_sha256']:
            raise ValueError('Prepared sample contents do not match their frozen identity')
        if comparison_identity(snapshot)!=protocol['config_sha256']:
            raise ValueError('Prepared run configuration/code/source differs from protocol')
        sid=snapshot['config'].get('strategy',{}).get('snapshot_id') if snapshot['config'].get('strategy',{}).get('enabled') else None
        if sid!=protocol[arm+'_snapshot']:
            raise ValueError('Prepared run has the wrong strategy snapshot')
        if sid is not None:
            bundle=snapshot['config']['strategy'].get('bundle')
            if not bundle or bundle.get('snapshot_id')!=sid or digest(bundle['snapshot'])!=sid or any(
                    digest(entry)!=version for version,entry in bundle['entries'].items()) or set(bundle['entries'])!=set(bundle['snapshot']['versions']):
                raise ValueError('Prepared strategy bundle does not match its declared snapshot')
        ids={row['id'] for row in selected}
        if ids!=set(protocol['sample_classes']) or len(ids)!=len(selected):
            raise ValueError('Prepared sample set differs from frozen protocol')
        expected={r['id']:r for r in self.get('splits',protocol['split_id'])['samples']}
        if any(row['image_sha256']!=expected[row['id']]['image_sha256'] or
               row['task_type']!=expected[row['id']]['task_type'] for row in selected):
            raise ValueError('Prepared sample image/task differs from frozen split')
        if (root/'samples').exists() and any((root/'samples').iterdir()):
            raise ValueError('Evaluation registration must precede all sample execution')
        value={'protocol_id':protocol_id,'arm':arm,'run_root':str(root),
               'config_file_sha256':file_hash(root/'config.json'),'selected_file_sha256':file_hash(root/'selected.json'),
               'prompts_file_sha256':file_hash(root/'prompts_snapshot.json'),
               'registered_at':datetime.now(timezone.utc).isoformat()}
        key=digest(value)
        immutable_json(self.root/'registrations'/(key+'.json'),value)
        return key

    def freeze_protocol(self, protocol):
        required={'split_id','candidate_snapshot','control_snapshot','sample_classes','metrics',
                  'evaluator_sha256','references_sha256','config_sha256','min_per_class','max_extra_calls_per_sample',
                  'max_extra_tokens_per_sample','threshold_basis'}
        if not required<=set(protocol) or set(protocol)-required-{'aggregate_metrics'}:
            raise ValueError('Protocol fields must be exactly: '+', '.join(sorted(required)))
        split=self.get('splits',protocol['split_id'])
        validation_ids={r['id'] for r in split['samples'] if r['partition']=='validation'}
        classes=protocol['sample_classes']
        if not classes or not set(classes)<=validation_ids or not set(classes.values())<= {'applicable','counterexample'}:
            raise ValueError('Protocol samples must belong to validation and have explicit applicability classes')
        if type(protocol['min_per_class']) is not int or protocol['min_per_class']<1:
            raise ValueError('Positive class minimum required')
        if not protocol['threshold_basis']:
            raise ValueError('Document the development basis for thresholds')
        for field in ('evaluator_sha256','references_sha256','config_sha256','candidate_snapshot'):
            if not isinstance(protocol[field],str) or len(protocol[field])!=64:
                raise ValueError('Expected content identity: '+field)
        for field in ('max_extra_calls_per_sample','max_extra_tokens_per_sample'):
            finite(protocol[field],field,0)
        tasks={r['task_type'] for r in split['samples'] if r['id'] in classes}
        if set(protocol['metrics'])!=tasks:
            raise ValueError('One explicit metric protocol is required per selected task')
        for task, metric in protocol['metrics'].items():
            fields={'name','min_delta','max_regression_fraction','max_failure_increase','correct_at'}
            if not fields<=set(metric) or set(metric)-fields-{'aggregation'} or not metric['name']:
                raise ValueError('Invalid metric definition for '+task)
            aggregation=metric.get('aggregation','mean_per_sample')
            if aggregation not in ('mean_per_sample','corpus_only'):raise ValueError('Unknown metric aggregation')
            numeric=fields-{'name'}
            if aggregation=='corpus_only':
                if metric['correct_at'] is not None or metric['max_regression_fraction'] is not None:
                    raise ValueError('Corpus-only metrics cannot claim per-sample correctness/regressions')
                if metric['name'] not in protocol.get('aggregate_metrics',{}).get(task,{}):
                    raise ValueError('Corpus-only primary metric requires its explicit aggregate gate')
                numeric-= {'correct_at','max_regression_fraction'}
            for field in numeric:
                finite(metric[field],field)
            if any(not 0<=metric[k]<=1 for k in numeric & {'max_regression_fraction','max_failure_increase','correct_at'}):
                raise ValueError('Metric fractions must lie in [0,1]')
        for task,components in protocol.get('aggregate_metrics',{}).items():
            if task not in tasks or not isinstance(components,dict) or not components:raise ValueError('Invalid aggregate task specification')
            for name,rule in components.items():
                if not name or set(rule)!={'min_delta'}:raise ValueError('Invalid aggregate metric gate')
                finite(rule['min_delta'],'aggregate min_delta')
        key=digest(protocol)
        immutable_json(self.root/'protocols'/(key+'.json'),protocol)
        return key

    def evaluate(self, protocol_id, pair):
        """A sealed pair retains every planned ID and all supplied scoring evidence."""
        protocol=self.get('protocols',protocol_id)
        split=self.get('splits',protocol['split_id'])
        expected=set(protocol['sample_classes'])
        if set(pair)!={'protocol_id','control','candidate','maintenance_cost','evaluator_sha256','provenance'}:
            raise ValueError('Invalid paired evaluation envelope')
        if pair['protocol_id']!=protocol_id or pair['evaluator_sha256']!=protocol['evaluator_sha256']:
            raise ValueError('Evaluator or protocol identity differs')
        if not pair['provenance']:
            raise ValueError('Scoring source provenance required')
        records={}
        for arm in ('control','candidate'):
            data=pair[arm]
            fields={'config_sha256','snapshot_id','rows','run_ref'}
            if not fields<=set(data) or set(data)-fields-{'aggregates'} or not data['run_ref']:
                raise ValueError('Arm needs frozen configuration and run reference')
            if data['config_sha256']!=protocol['config_sha256'] or data['snapshot_id']!=protocol[arm+'_snapshot']:
                raise ValueError('Unpaired configuration or wrong strategy snapshot')
            rows=data['rows']
            if len({r['id'] for r in rows})!=len(rows) or not {r['id'] for r in rows}<=expected:
                raise ValueError('Duplicate or unplanned evaluation rows')
            records[arm]={r['id']:r for r in rows}
        costs=pair['maintenance_cost']
        if set(costs)!={'calls','tokens'}:
            raise ValueError('Maintenance cost must explicitly include calls and tokens')
        for k,v in costs.items(): finite(v,k,0)
        issues=[]
        tasks={r['id']:r['task_type'] for r in split['samples']}
        normalized={}
        for arm in ('control','candidate'):
            normalized[arm]={}
            for sid in sorted(expected):
                row=records[arm].get(sid)
                if row is None:
                    issues.append(arm+':missing_record:'+sid)
                    normalized[arm][sid]={'score':0.,'failed':True,'fallback':False,'calls':0,'tokens':0}
                    continue
                if set(row)!={'id','score','answer_nonempty','execution_status','calls','tokens','prediction_sha256'}:
                    raise ValueError('Unexpected scored row fields')
                for k in ('calls','tokens'): finite(row[k],k,0)
                if type(row['answer_nonempty']) is not bool:
                    raise ValueError('answer_nonempty must be boolean')
                if not isinstance(row['prediction_sha256'],str) or len(row['prediction_sha256'])!=64:
                    raise ValueError('Prediction hash required')
                failed=not row['answer_nonempty'] or row['execution_status'] not in ('completed','model_fallback','tool_limited')
                score=row['score']
                if score is None:
                    if not failed and protocol['metrics'][tasks[sid]].get('aggregation','mean_per_sample')!='corpus_only':
                        issues.append(arm+':missing_score:'+sid)
                    score=0.
                finite(score,'score',0)
                if score>1: raise ValueError('Scores must be explicitly normalized to [0,1] by the declared evaluator')
                normalized[arm][sid]={'score':0. if failed else score,'failed':failed,
                    'fallback':row['execution_status']=='model_fallback','calls':row['calls'],'tokens':row['tokens']}
        groups=evaluation_groups(protocol,split)
        summaries=[]
        for (task,subset),ids in sorted(groups.items()):
            metric=protocol['metrics'][task]; count=len(ids)
            corpus_only=metric.get('aggregation')=='corpus_only'
            before=[normalized['control'][sid] for sid in ids];after=[normalized['candidate'][sid] for sid in ids]
            delta=sum(b['score']-a['score'] for a,b in zip(before,after))/count
            regressions=None if corpus_only else sum(a['score']>=metric['correct_at'] and b['score']<metric['correct_at'] for a,b in zip(before,after))
            failures=(sum(r['failed'] for r in after)-sum(r['failed'] for r in before))/count
            passed=(corpus_only or (delta>=metric['min_delta'] and regressions/count<=metric['max_regression_fraction'])) and failures<=metric['max_failure_increase']
            summaries.append({'task':task,'subset':subset,'metric':metric['name'],'denominator':count,
                'aggregation':metric.get('aggregation','mean_per_sample'),
                'control_mean':None if corpus_only else sum(r['score'] for r in before)/count,
                'candidate_mean':None if corpus_only else sum(r['score'] for r in after)/count,
                'delta':None if corpus_only else delta,'correct_to_wrong':regressions,'failure_increase':failures,
                'control_failures':sum(r['failed'] for r in before),'candidate_failures':sum(r['failed'] for r in after),
                'control_fallbacks':sum(r['fallback'] for r in before),'candidate_fallbacks':sum(r['fallback'] for r in after),
                'passes_thresholds':passed})
        aggregate_values={arm:validate_aggregates(protocol,split,pair[arm].get('aggregates',[])) for arm in ('control','candidate')}
        aggregate_summaries=[]
        for key,before in sorted(aggregate_values['control'].items()):
            task,subset,name=key;after=aggregate_values['candidate'][key]
            delta=after-before
            aggregate_summaries.append({'task':task,'subset':subset,'metric':name,'denominator':len(groups[task,subset]),
                'control_score':before,'candidate_score':after,'delta':delta,
                'passes_thresholds':delta>=protocol['aggregate_metrics'][task][name]['min_delta']})
        for task in protocol['metrics']:
            for subset in ('applicable','counterexample'):
                if len(groups[task,subset])<protocol['min_per_class']:
                    issues.append('insufficient_class:'+task+':'+subset)
        extra={k:(sum(r[k] for r in normalized['candidate'].values())+costs[k]-sum(r[k] for r in normalized['control'].values()))/len(expected) for k in ('calls','tokens')}
        cost_pass=all(extra[k]<=protocol['max_extra_'+k+'_per_sample'] for k in extra)
        pair_id=digest(pair)
        immutable_json(self.root/'pairs'/(pair_id+'.json'),pair)
        report={'schema':'paired_validation_v1','protocol_id':protocol_id,'pair_id':pair_id,
                'candidate_snapshot':protocol['candidate_snapshot'],'sample_count':len(expected),'groups':summaries,
                'aggregate_groups':aggregate_summaries,
                'extra_cost_per_sample':extra,'maintenance_cost':costs,'cost_pass':cost_pass,'issues':issues,
                'passes_numeric_gate':not issues and cost_pass and all(s['passes_thresholds'] for s in summaries+aggregate_summaries),
                'release_eligible':False,
                'release_blocker':'Run/scorer provenance must be independently bound before publication; supplied claims alone are insufficient.'}
        key=digest(report)
        immutable_json(self.root/'reports'/(key+'.json'),report)
        return key,report
