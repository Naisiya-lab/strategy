"""Execute first-plan branches without additional strategy model calls."""
from copy import deepcopy


def errors(value):
    branches=value.get('supplement_conditions')
    if not isinstance(branches,list) or len(branches)>4:
        return ['supplement_conditions must be a list of at most four authorized branches; [] allowed']
    ids=set()
    for b in branches:
        if not isinstance(b,dict) or any(not isinstance(b.get(k),str) or not b[k].strip() for k in ('id','when','task')) or b.get('role') not in ('understand','select'):
            return ['Each supplement condition needs id, when, task strings and role understand/select']
        if b['id'] in ids:return ['Supplement condition IDs must be unique']
        ids.add(b['id'])
    return []


def context(task, value):
    value=dict(value)
    initial=task.state.get('strategy_decisions',{}).get('r00_initial',{}).get('plan',{})
    value['authorized_supplements']=initial.get('supplement_conditions',[])
    value['investigation_ledger']=list(task.state.get('planned_investigations',{}).values())
    value['review_issue_ledger']=[{'round':h.get('round'),'issues':h.get('effective_judgment',h.get('judgment',{})).get('issues',[])}
                                  for h in task.state['history'] if 'judgment' in h or 'effective_judgment' in h]
    ref=task.ev.latest('structure')
    tables=task.ev.get(ref)['value'].get('tables',[]) if ref else []
    value['current_table_ids']=[t['id'] for t in tables]
    value['structure_available']=bool(ref and ref not in task.state.get('structure_tool_failures',{}))
    value['mapping_available']=bool(task.ev.latest('extraction'))
    return value


def execute(task, output, key, owner):
    if key in task.state['requests']:return task.state['requests'][key]['result']
    args=output.get('arguments',{});branch_id=args.get('branch_id');gap=args.get('need') or args.get('scope')
    plan=task.state['strategy_decisions']['r00_initial']['plan']
    branch=next((b for b in plan.get('supplement_conditions',[]) if b['id']==branch_id),None)
    wanted='understand' if output['action']=='request_structure' else 'select'
    ledger=task.state.setdefault('planned_investigations',{})
    if not branch or branch['role']!=wanted or not isinstance(gap,str) or not gap.strip():
        result={'ok':False,'new_evidence':False,'error':'Name an authorized branch_id and its concrete unresolved need. No new strategy call or unauthorized role is permitted.'}
    elif branch_id in ledger:
        result=dict(ledger[branch_id]['result'],cache=True,new_evidence=False,new_evidence_refs=[],actual_return_to=owner,
                    instruction='This authorized investigation already ran. Use its evidence; report a specific supported conflict for repair or retain uncertainty. Rephrasing the need does not authorize a repeat.')
        if result.get('evidence_ref'):
            try:task.ev.get(result['evidence_ref'])
            except ValueError:
                result={'ok':False,'cache':True,'new_evidence':False,
                        'error':'Prior investigation evidence was invalidated. Use current evidence_directory or retain uncertainty; do not reuse the stale result.'}
    elif branch.get('evidence_kind') == 'structured_region' and not task.ev.latest('structure'):
        result={'ok':False,'new_evidence':False,'error':'This structured_region branch requires existing valid transcription. Use available evidence or an authorized missing-structure branch; no selection call was made.'}
    else:
        operation=key+'_'+wanted
        # Bind only the authorized factual task, not an answer suggested by the requester.
        prior=deepcopy(task.state.get('strategy_plan',{}))
        task.state['strategy_plan']=dict(prior,tasks={**prior.get('tasks',{}),wanted:branch['task']})
        if task.options.get('evidence_contract') and wanted == 'select':
            task.state['strategy_plan']['selection_evidence'] = branch['evidence_kind']
        task.save()
        before={e['evidence_ref'] for e in task.ev.directory()}
        try:
            if wanted=='understand':
                ref=task.ev.latest('structure')
                result={'evidence_ref':ref,'cache':True,'new_evidence':False} if ref else {'evidence_ref':task.structure(operation),'execution':'full_table_transcription'}
            else:
                result=task.select(branch['task'],operation)
            refs=[e['evidence_ref'] for e in task.ev.directory() if e['evidence_ref'] not in before and e['kind']!='selection']
            result.update(new_evidence=result.get('new_content', bool(refs)) if task.options.get('evidence_contract') else bool(refs),new_evidence_refs=refs,actual_return_to=owner)
            if result.get('evidence_ref') and result.get('primary',True):task.state['primary_evidence_ref']=result['evidence_ref']
        except ValueError as exc:
            from .adaptive_pipeline import BudgetExceeded
            if isinstance(exc,BudgetExceeded):raise
            result={'ok':False,'new_evidence':False,'error':str(exc)}
        finally:
            task.state['strategy_plan']=prior
        ledger[branch_id]={'branch_id':branch_id,'reported_gap':gap,'requester':owner,'evidence_before':sorted(before),'result':result}
    task.state['requests'][key]={'owner':owner,'action':output['action'],'arguments':args,'result':result}
    task.state['last_tool_result']=result;task.save()
    return result


def repair(task,key):
    repair=task.state['repair'];target=repair['target'];role='understand' if target in ('structure','add_structure') else 'select' if target in ('selection','add_selection') else None
    plan=task.state['strategy_decisions']['r00_initial']['plan']
    authorized=set(plan['roles'])|{b['role'] for b in plan.get('supplement_conditions',[])}
    if role and role not in authorized:
        return task.finish('repair_outside_initial_authorization','uncertain')
    task.state['feedback']=repair['issues']
    if not repair.get('invalidation_complete'):
        kinds=('structure',) if role=='understand' else ('selection','extraction','crop','crop_set') if role=='select' else ()
        if task.options.get('simple_workflow') and role == 'understand':
            kinds = ('structure', 'selection', 'extraction', 'crop', 'crop_set')
        refs=[e['evidence_ref'] for e in task.ev.directory() if e['kind'] in kinds or e['kind']=='candidate']
        if refs:task.ev.invalidate(refs,'checker_confirmed_repair')
        task.state.pop('primary_evidence_ref',None)
        if role:
            task.state.pop('selected_image_ref', None)
        repair['invalidation_complete']=True;task.save()
    if role and not repair.get('role_completed'):
        result = repair_role(task, role, key, 'Repair the confirmed evidence-scope issues; preserve original question requirements.')
        if task.options.get('simple_workflow') and result.get('ok') is False:
            repair['execution_error'] = result
            task.save()
            return task.finish('repair_execution_failed', 'uncertain')
        if result.get('evidence_ref'):task.state['primary_evidence_ref']=result['evidence_ref']
        repair['role_completed']=True;task.save()
    if (task.options.get('simple_workflow') and role == 'understand' and 'select' in plan['roles']
            and not repair.get('dependent_selection_completed')):
        result = repair_role(task, 'select', key + '_dependent', 'Re-select the necessary evidence from the rebuilt structure; preserve all confirmed feedback.')
        if result.get('ok') is False:
            repair['execution_error'] = result
            task.save()
            return task.finish('repair_execution_failed', 'uncertain')
        if result.get('evidence_ref'):
            task.state['primary_evidence_ref'] = result['evidence_ref']
        repair['dependent_selection_completed'] = True
        task.save()
    task.state.update(round=1,turn=0,phase='solve',candidate=None)
    task.state.pop('last_tool_result',None);task.save()


def repair_role(task, role, key, need):
    from table_tools import ProgramError
    from .adaptive_pipeline import BudgetExceeded
    try:
        if role == 'understand':
            return {'evidence_ref': task.structure(key + '_understand')}
        return task.select(need, key + '_select')
    except (ValueError, ProgramError) as exc:
        if not task.options.get('simple_workflow') or isinstance(exc, BudgetExceeded):
            raise
        return {'ok': False, 'error': str(exc), 'role': role}
