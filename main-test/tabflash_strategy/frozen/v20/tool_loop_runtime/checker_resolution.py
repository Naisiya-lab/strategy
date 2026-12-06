"""Resolve recognized-table conflicts without silently changing axis representation."""


def reconcile_structure(judgment,checked,structural):
    issues=structural.get('issues',[])
    if not issues:return checked
    result=dict(checked)
    layouts=[{'check_index':i,**issue['axis_layout']} for i,issue in enumerate(issues) if 'axis_layout' in issue]
    if layouts:
        # Carry both the representation and whether the question specified it.
        result['axis_output_contracts']=layouts
    if checked.get('status')!='passed':return result
    resolved=judgment.get('resolved_checks',[])
    covered=set()
    for r in resolved if isinstance(resolved,list) else []:
        if not isinstance(r,dict) or type(r.get('check_index')) is not int:continue
        i=r['check_index']
        if not 0<=i<len(issues):continue
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in ('observation','location')):continue
        layout=issues[i].get('axis_layout')
        if layout and not (layout.get('representation_source')=='host_default'
                           and layout.get('matches_physical_anchors')):
            # Only exact anchor serialization under a host default may be
            # resolved here. Explicit requirements and other mismatches remain.
            continue
        covered.add(i)
    if covered!=set(range(len(issues))):
        result.update(status='uncertain',return_to='none',issues=issues)
        pending=[issues[i] for i in range(len(issues)) if i not in covered]
        if (not judgment.get('issues') and pending and
                all(i.get('axis_layout',{}).get('matches_physical_anchors') and
                    i['axis_layout'].get('representation_source')!='host_default' for i in pending)):
            # Exact anchor-only serialization is actionable under the established
            # logical-position contract. Use the existing single rework allowance.
            result.update(status='needs_revision',return_to='solve',
                          issues=[dict(i,source_stage='solve') for i in pending],
                          routing_basis='host_axis_representation; recognized values match physical anchors exactly')
    return result
