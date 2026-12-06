"""Delta-only maintenance input: execution evidence, not another visual solve."""
from copy import deepcopy
from .explicit_workflow import outcome
from .request_evidence import history


def build_context(task, result):
    evidence=[]
    for ref, item in task.ev.state['artifacts'].items():
        entry={'evidence_ref':ref,'kind':item['kind'],'valid_for_solving':item['valid']}
        if item['kind'] == 'structure_observation':
            entry['observations']=item['value'].get('observations',[])
        evidence.append(entry)
    decisions=[{'kind':d.get('kind'),'roles':d['plan'].get('roles',[]),
                'return_to':d['plan'].get('return_to'),'resolve':d['plan'].get('resolve',False),
                'actual_results':[dict(outcome(r['result']), role=r['role']) for r in d.get('results',[])]}
               for d in task.state.get('strategy_decisions',{}).values()]
    candidates = [{'evidence_ref': ref, 'answer': item['value'].get('answer'),
                   'valid_for_solving': item['valid']}
                  for ref, item in task.ev.state['artifacts'].items() if item['kind'] == 'candidate']
    return {'task':task.row['question'],'existing_memory':task.memory,
            'final_answer':result.get('answer'),
            'candidate_history':candidates,
            'actual_role_decisions':decisions,'evidence_directory':evidence,
            'actual_role_calls':task.state['path'],
            'role_request_evidence':history(task.folder),
            'current_maintenance_input':{'role':'strategy_maintenance','original_image_attached':False,'scope':'THIS maintenance call only; never infer earlier role inputs from this'},
            'authorized_investigations':list(task.state.get('planned_investigations',{}).values()),
            'failed_requests':[{'owner':r['owner'],'action':r['action'],
                'branch_id':(r.get('arguments') or {}).get('branch_id'), 'error':outcome(r['result'])['error']}
                for r in task.state.get('requests',{}).values() if r['result'].get('ok') is False],
            'selection_outcomes':[outcome(r) for r in task.state.get('selection_outcomes',{}).values()],
            'evidence_record_boundary':'requested_task describes intent only. actual_artifact_kind is the delivered artifact: extraction/structure is NOT an image crop. actual_return_to is observed routing, not inferred. new_content is NOT resolved uncertainty. Do not invent absent hops or claim visual inspection from extracted HTML.',
            'effective_judgment':result.get('checker_output'),
            'rework_history':task.state['history'],
            'execution_status':result['execution_status'],
            'verification_status':result.get('verification_status'),
            'termination_reason':result.get('termination_reason'),
            'repair_execution':{'requested':bool(task.state.get('repair')),
                'target':task.state.get('repair',{}).get('target'),
                'source_role_completed':task.state.get('repair',{}).get('role_completed',False),
                'dependent_selection_completed':task.state.get('repair',{}).get('dependent_selection_completed',False),
                'execution_error':task.state.get('repair',{}).get('execution_error'),
                'answer_reworked':result.get('rework_used',False),
                'post_rework_judgments':[h.get('effective_judgment',h.get('judgment')) for h in task.state['history']
                                         if h.get('round',0)>0 and ('judgment' in h or 'effective_judgment' in h)]},
            'no_progress':{role:task.state.get(role+'_no_progress',{}) for role in ('solve','check')},
            'feedback_status':'checker_only_not_ground_truth',
            'maintenance_mode':'compact_delta_no_image',
            'instruction':'Write at most two short, nonredundant conditional updates only when this execution provides a new observation or countercondition. This maintenance call has no image or full HTML. Earlier role attachments are recorded separately in role_request_evidence; unknown means unknown. Do not transfer your own attachment state to understand/solve/check. Original images can support judgments without extra crops; crops are optional aids, never prerequisites. Do not infer table facts, answer correctness, causal role benefit, or optimal routes. A reported conflict is not an executed repair, and an executed repair is not a verified correction: use repair_execution and termination_reason. Tool failures are interface failures, not evidence a role is unnecessary or that failure should be ignored. Fallback evidence permits continuation but does not establish route benefit. Existing rules need not be rephrased. Return updates:[] when nothing defensible changes. Keep each condition/do/avoid/limits concise. Cite only listed evidence references; observations remain fallible.'}


def call_config(cfg):
    result=deepcopy(cfg)
    budget = cfg['max_tokens']['strategy'] if cfg.get('strategy_controller',{}).get('durable_memory') else 2048
    result['max_tokens']['strategy']=budget
    result['communication']['format_retries']=0
    result['adaptive']['empty_length_max_tokens']=budget
    return result
