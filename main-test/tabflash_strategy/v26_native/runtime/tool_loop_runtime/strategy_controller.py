"""Strategy-owned role composition. No benchmark metadata enters decisions."""
from copy import deepcopy
import json
from pathlib import Path

from . import transport
from .adaptive_pipeline import AdaptiveTask, BudgetExceeded
from .protocol import ProtocolError
from .stages import invoke

ROLES = ('understand', 'select', 'solve', 'check')


def decision_errors(value, initial):
    if not isinstance(value, dict):
        return ['Return an object']
    errors = plan_errors(value) if initial else []
    if not initial:
        roles = value.get('roles')
        if not isinstance(roles, list) or any(r not in ('understand', 'select') for r in roles) or len(set(roles)) != len(roles):
            return ['Adjustment roles contain only unique optional understand/select; [] means reuse evidence']
        if value.get('return_to') not in ('solve', 'check') or type(value.get('resolve')) is not bool:
            errors.append('Adjustment requires return_to:solve/check and resolve:boolean')
        if value.get('resolve') and value.get('return_to') != 'solve':
            errors.append('resolve=true must return_to=solve')
        if not isinstance(value.get('tasks'), dict) or any(not isinstance(value['tasks'].get(r), str) or not value['tasks'][r].strip() for r in roles):
            errors.append('Each optional role needs its own factual verification task')
        if not isinstance(value.get('reason'), str) or not value['reason'].strip():
            errors.append('Explain expected evidence benefit or why existing evidence suffices')
    assessment = value.get('assessment', {})
    if not isinstance(assessment, dict) or any(not isinstance(assessment.get(k), str) or not assessment[k].strip()
            for k in ('task_need', 'structure_risk', 'localization_risk', 'coverage', 'role_benefit')):
        errors.append('assessment requires task_need, structure_risk, localization_risk, coverage, role_benefit strings')
    ids = value.get('experience_ids', {})
    if value.get('understanding_mode', 'supplement') not in ('supplement', 'rebuild'):
        errors.append('understanding_mode must be supplement or rebuild')
    if value.get('understanding_mode') == 'rebuild' and 'understand' not in value.get('roles', []):
        errors.append('Rebuilding requires the understand role')
    if not isinstance(ids, dict) or any(k not in (*ROLES, 'routing') or not isinstance(v, list) or any(not isinstance(i, str) for i in v) for k,v in ids.items()):
        errors.append('experience_ids maps roles/routing to lists of applicable catalog IDs')
    return errors


def configure(cfg):
    # A distinct role and trace, sharing the solver's provider/model by default.
    for name in ('models', 'role_apis', 'max_tokens', 'reasoning_effort'):
        if 'solve' in cfg.get(name, {}):
            cfg[name].setdefault('strategy', deepcopy(cfg[name]['solve']))
    for name in ('max_text_utf8_bytes', 'token_budgets'):
        values = cfg.get('context', {}).get(name, {})
        if 'solve' in values:
            values.setdefault('strategy', deepcopy(values['solve']))


def freeze_memory(cfg):
    options = cfg['strategy_controller']
    if options.get('routing_mode', 'dynamic') not in ('dynamic', 'fixed'):
        raise ValueError('routing_mode must be dynamic or fixed')
    if options.get('routing_mode') == 'fixed':
        roles = options.get('fixed_roles', [])
        if plan_errors({'roles': roles, 'reason': 'fixed experimental route', 'tasks': {r: 'fixed task' for r in roles}}):
            raise ValueError('Fixed roles must be a valid full initial route')
    learning = options.get('batch_learning', {})
    if learning.get('enabled'):
        if options.get('interface_version') != 2 or not options.get('maintain', True):
            raise ValueError('Batch learning requires interface v2 and maintenance')
        if type(learning.get('size')) is not int or learning['size'] < 1:
            raise ValueError('Batch size must be a positive integer')
        if cfg.get('domain_scheduling'):
            raise ValueError('Batch learning cannot use domain scheduling')
    if cfg.get('path_diagnostic'):
        raise ValueError('Fixed-path diagnostics cannot be combined with strategy control')
    if cfg.get('online_strategy', {}).get('enabled') or cfg.get('strategy', {}).get('enabled'):
        raise ValueError('Use controller memory only; legacy strategy injection/maintenance is a separate experiment')
    if options.get('memory_file'):
        options['memory'] = transport.read_json(Path(options['memory_file']))
    entries = options.get('memory', [])
    if not isinstance(entries, list) or len(entries) > 32:
        raise ValueError('Frozen memory must contain at most 32 experiences')
    for entry in entries:
        checked = dict(entry, evidence_refs=entry.get('evidence_refs') or ['external_provenance']) if options.get('interface_version') == 2 else entry
        problems = memory_errors({'updates': [checked]})
        if problems:
            raise ValueError('; '.join(problems))
    if len(json.dumps(entries, ensure_ascii=False).encode()) > 24000:
        raise ValueError('Frozen memory exceeds 24000 bytes; select a smaller bundle explicitly')
    options['memory'] = deepcopy(entries)
    if options.get('interface_version') == 2:
        from .controller_batches import compact
        from .strategy_guards import memory_risks
        options['memory_quarantine'] = [{'entry': e, 'risks': memory_risks(e)} for e in entries if memory_risks(e)]
        options['memory'] = [compact(e) for e in entries if not memory_risks(e)]
    options['memory_sha256'] = transport.digest(json.dumps(options['memory'], sort_keys=True).encode())


def plan_errors(value):
    errors = []
    roles = value.get('roles')
    if not isinstance(roles, list) or any(r not in ROLES for r in roles) or len(set(roles)) != len(roles):
        return ['roles must be a unique list of understand/select/solve/check']
    if roles[-2:] != ['solve', 'check']:
        errors.append('roles must end with mandatory solve, check')
    if not isinstance(value.get('reason'), str) or not value['reason'].strip():
        errors.append('reason must explain the current evidence need')
    tasks = value.get('tasks')
    if not isinstance(tasks, dict) or any(not isinstance(tasks.get(r), str) or not tasks[r].strip() for r in roles):
        errors.append('tasks must give a concrete instruction for every selected role')
    return errors


def memory_errors(value):
    entries = value.get('updates')
    if not isinstance(entries, list) or len(entries) > 8:
        return ['updates must be a list of at most 8 entries; [] is allowed']
    for entry in entries:
        if not isinstance(entry, dict):
            return ['Each update must be an object']
        action = entry.get('action', 'add')
        if action not in ('add', 'revise', 'support', 'retire'):
            return ['Update action must be add/revise/support/retire']
        if action != 'add' and (not isinstance(entry.get('experience_id'), str) or not entry['experience_id']):
            return ['Existing-experience update needs experience_id']
        if action in ('support', 'retire'):
            field = 'observation' if action == 'support' else 'reason'
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                return ['Update needs a concise ' + field]
            if not isinstance(entry.get('evidence_refs'), list) or not entry['evidence_refs']:
                return ['Updates need supporting current evidence_refs']
            continue
        if not isinstance(entry, dict) or entry.get('kind') not in ('role', 'routing'):
            return ['Each update needs kind role/routing']
        if any(not isinstance(entry.get(k), str) or not entry[k].strip() for k in ('condition', 'do', 'avoid', 'limits')):
            return ['Each update needs nonempty condition, do, avoid, limits']
        if entry['kind'] == 'role' and entry.get('role') not in ROLES:
            return ['Role updates must target exactly one execution role']
        if entry['kind'] == 'routing' and plan_errors(dict(entry, reason='memory', tasks={r: 'memory' for r in ROLES})):
            return ['Routing updates need a valid roles list ending in solve/check']
        if not isinstance(entry.get('evidence_refs'), list) or not entry['evidence_refs']:
            return ['Updates need supporting current evidence_refs']
    return []


class StrategyTask(AdaptiveTask):
    def __init__(self, row, folder, cfg, prompts, client, log_path):
        configure(cfg)
        super().__init__(row, folder, cfg, prompts, client, log_path)
        self.options = cfg['strategy_controller']
        self.v2 = self.options.get('interface_version') == 2
        self.memory = deepcopy(self.options.get('memory', []))
        if self.v2:
            binding_path = self.folder / 'strategy_binding.json'
            binding = {'memory_sha256': self.options.get('memory_sha256'),
                       'batch_index': self.options.get('batch_index'), 'memory': self.memory}
            if self.options.get('durable_memory'):
                binding['library_sha256'] = self.options.get('library_sha256')
            if binding_path.exists() and transport.read_json(binding_path) != binding:
                raise ValueError('Sample strategy binding changed; resume with its original batch snapshot')
            transport.save_json(binding_path, binding)
        self.prompts = dict(prompts)
        root = Path(__file__).parent / 'prompts' / 'adaptive'
        self.prompts['strategy'] = (root / 'strategy.txt').read_text(encoding='utf-8')
        if self.v2:
            self.prompts['strategy'] = (root / 'strategy_v2.txt').read_text(encoding='utf-8')
            for role in ROLES:
                self.prompts[role] += '\nAssignments and candidate experiences are unverified suggestions, not source facts. Independently determine counts, spans, values and indexing from original inputs. If an assignment states a count or convention, treat it as a hypothesis to test, never a constraint. Image geometry cannot establish an unstated answer serialization convention. A clear complete image does not rule out attention-focusing benefits.'
            self.prompts['understand'] += '\nWhen understanding_mode=targeted_supplement, inspect the ORIGINAL IMAGE anew for the assigned questions. Return only {"observations":[{"question":"fact to investigate","finding":"observed finding or unresolved ambiguity","image_location":"visual location","status":"observed or uncertain or contradicts_structure"}]}. Do not transcribe replacement tables, inherit earlier conclusions, supply the final answer, or invent an unstated indexing/serialization convention. Existing structure is a fallible comparison artifact.'
        for role in ('solve', 'check'):
            self.prompts[role] += '\nStrategy controller is active. You may request missing evidence, but requests for roles are advisory: the strategy agent decides which roles to invoke. Follow your assigned task without replacing the original question.'
        self.prompts['select'] += '\nYou only select evidence. Never schedule another agent. Without existing structure, choose original_image or image_region; report missing structure if necessary.'
        self.prompts['select'] = self.prompts['select'].replace('Otherwise describe scope; the host obtains structure and asks you to resolve localization once.', 'Otherwise use image evidence; only the strategy agent may schedule understanding.')
        self.prompts['solve'] = self.prompts['solve'].replace('In selection-first architecture, submit your answer using the provided evidence; the checker may request additional evidence.', 'The strategy agent controls composition; evidence requests are allowed in both standalone folders.')
        if self.options.get('planned_supplements'):
            self.prompts['strategy'] = (root / 'strategy_planned.txt').read_text(encoding='utf-8')
            for role in ('solve','check'):
                self.prompts[role] += '\nUse authorized_supplements only: request a branch_id with a concrete unresolved need matching its condition. No further strategy consultation occurs. investigation_ledger records completed investigations; do not repeat them with new wording. Understanding always transcribes the WHOLE table. Preserve explicit row_id versus column_id and the requested indices; do not copy schema shorthand row_id/column_id literally.'
            self.prompts['check'] += '\nReview against original pixels and candidate in one coherent investigation. Track specific unresolved facts in issues and retain the same issue_id for the same gap. Request only new observations that can resolve a stated conflict. Re-reading the same HTML is not independent confirmation. On rework focus on confirmed corrections and affected dependencies. Never treat consensus or budget exhaustion as evidence of correctness.'
        if self.options.get('simple_workflow'):
            # Replace prompts; do not accumulate old, conflicting tool instructions.
            for role in (*ROLES, 'strategy'):
                self.prompts[role] = (root / (('evidence_' if self.options.get('evidence_contract') and role in ('strategy','select') else 'explicit_' if self.options.get('explicit_workflow') and role in ('strategy','select','check') else 'simple_') + role + '.txt')).read_text(encoding='utf-8')

        if self.options.get('evidence_contract'):
            from .strategy_interface import plan_interface
            self.prompts['strategy'] += '\n' + plan_interface()

    def select(self, need, key):
        if self.options.get('explicit_workflow'):
            from .explicit_workflow import select
            return select(self, need, key, super().select)
        return super().select(need, key)

    def call(self, role, stage, context):
        context = dict(context)
        if self.options.get('planned_supplements') and role == 'strategy' and stage == 'r00_initial_strategy':
            context['_strategy_interface'] = 'adaptive_strategy_initial_planned'
        if self.state.get('strategy_execution'):
            context['strategy_execution'] = self.state['strategy_execution']
        current = self.state.get('strategy_plan', {})
        context['assigned_task'] = current.get('tasks', {}).get(role, '')
        context['role_experience'] = [e for e in self.memory if e['kind'] == 'role' and e['role'] == role]
        if self.v2:
            ids = current.get('experience_ids', {}).get(role, [])
            context['role_experience'] = [e for e in context['role_experience'] if e.get('id') in ids]
            context['assignment_boundary'] = 'Assignments specify facts to investigate, not established answers. Verify claims independently against original inputs. Experiences are conditional experimental hypotheses, not truth.'
            from .strategy_guards import assignment_risks, ROLE_QUESTIONS
            risks = assignment_risks(context['assigned_task'])
            if role in ROLES and risks and not self.options.get('explicit_workflow'):
                self.state.setdefault('assignment_guards', {})[stage] = {'original': context['assigned_task'], 'risks': risks}
                context['assigned_task'] = ROLE_QUESTIONS[role]
                context['assignment_boundary'] += ' The original assignment contained an unverified count; use the original question and determine counts independently.'
        context['strategy_memory_sha256'] = self.options.get('memory_sha256')
        if self.progress_guard() and role == 'understand':
            rebuilding = next((d for d in self.state.get('strategy_decisions', {}).values()
                if d.get('rebuild_started') and 'understand' not in d['completed_roles']), None)
            if rebuilding:
                context['structure_rebuild_reason'] = self.state.get('structure_tool_failures', {}).get(rebuilding['rebuild_source_ref'])
                context['rebuild_instruction'] = 'Reconstruct visible geometry so table tools can read it. Represent separate unequal-width blocks separately if appropriate; do not invent missing cells to make a rectangle.'
        if role == 'solve':
            context['capability_requests_allowed'] = not context.get('solver_finish_required', False)
        if role == 'select':
            context['structure_available'] = bool(self.ev.latest('structure'))
        if self.options.get('simple_workflow'):
            from .simple_workflow import slim_context
            context = slim_context(self, role, context)
            if self.options.get('explicit_workflow'):
                interface = {'strategy':('adaptive_strategy_evidence' if self.options.get('evidence_contract') else 'adaptive_strategy_fixed'), 'select':'adaptive_select_explicit', 'check':'adaptive_check_evidence'}
                if role in interface: context['_strategy_interface'] = interface[role]
                if role == 'select' and self.options.get('evidence_contract'):
                    context['required_evidence_kind'] = self.state.get('strategy_plan',{}).get('selection_evidence')
                if role == 'select' and self.state.get('selection_feedback'):
                    context['parameter_correction'] = self.state['selection_feedback']
                if role in ROLES:
                    context['assignment_boundary'] = 'Assignments name facts to establish, never verified answers. Independently use original inputs; do not adopt asserted values or comparisons as evidence.'
                if role in ('solve','check'):
                    from .explicit_workflow import outcome
                    context['selection_outcomes'] = [outcome(r) for r in self.state.get('selection_outcomes', {}).values()]
        if self.options.get('explicit_workflow') and role == 'select':
            previous_cfg = self.cfg
            self.cfg = deepcopy(self.cfg)
            self.cfg.setdefault('communication', {})['format_retries'] = 0
            try:
                output = super().call(role, stage, context)
                if self.options.get('evidence_contract'):
                    from .evidence_contract import enforce
                    enforce(self, output)
                if output.get('evidence_mode') in ('structured_region', 'full_structure') and not self.ev.latest('structure'):
                    raise ProtocolError(['No structure is supplied. Select original_image or image_region; selection cannot invoke understanding.'], 'adaptive_select_explicit')
                return output
            finally:
                self.cfg = previous_cfg
        return super().call(role, stage, context)

    def validate(self, candidate):
        if self.options.get('simple_workflow'):
            from .simple_workflow import validation
            return validation(candidate)
        return super().validate(candidate)

    def context(self):
        context = super().context()
        if getattr(self, 'options', {}).get('planned_supplements'):
            from .planned_execution import context as planned_context
            context = planned_context(self, context)
        if getattr(self, 'v2', False):
            refs = [e['evidence_ref'] for e in self.ev.directory() if e['kind'] == 'structure_observation']
            context['supplemental_observations'] = [self.ev.page(ref, max_chars=4000) for ref in refs[-3:]]
            context['supplemental_observations_omitted'] = max(0, len(refs) - 3)
            ref = self.ev.latest('structure')
            blocked = self.state.get('structure_tool_failures', {}).get(ref)
            context['blocked_table_tools'] = blocked
            context['structure_rebuild_available'] = bool(blocked and (self.state['round'] == 0 or not self.state.get('candidate')))
        return context

    def capabilities(self, output, key, owner):
        prior_decisions = set(self.state.get('strategy_decisions', {}))
        result = super().capabilities(output, key, owner)
        if not self.v2 or not self.progress_guard() or self.options.get('planned_supplements'):
            return result
        parts = [x['result'] for x in result['results']] if 'results' in result else [result]
        handled = self.state.setdefault('structure_failure_adjustments', {})
        failures = {p['blocked_structure_ref']: p for p in parts if p.get('blocked_structure_ref')}
        for ref, failure in failures.items():
            if ref in handled:
                continue
            already_considered = [k for k,d in self.state.get('strategy_decisions', {}).items()
                                  if k not in prior_decisions and d.get('observed_blocked_structure') == ref]
            if already_considered:
                handled[ref] = {'operation': already_considered[-1], 'via': 'requester_in_same_tool_batch'}
                continue
            adjustment_key = key + '_failure_adjustment'
            remaining = self.cfg['adaptive']['max_model_calls'] - len(self.client.state['calls'])
            if remaining <= self.cfg['adaptive']['reserved_check_calls'] + 2:
                adjustment = {'ok': False, 'new_evidence': False, 'error': 'Insufficient auxiliary budget for failure adjustment; retain checker allowance and use current evidence with explicit uncertainty.'}
            else:
                adjustment = self.capability({'action': 'request_structure', 'arguments': {
                    'need': 'Choose once how to proceed after a deterministic structure-tool failure: supplement understanding, select actual image regions, rebuild the broken structure if permitted, or return using current evidence.',
                    'failed_structure_ref': ref, 'tool_failure': failure['error']}}, adjustment_key, owner)
            handled[ref] = {'operation': adjustment_key, 'result': adjustment}
            if 'results' not in result:
                result = {'results': [{'result': result}]}
            result['results'].append({'result': adjustment, 'origin': 'strategy_failure_adjustment'})
        self.state['last_tool_result'] = result
        self.save()
        return result

    def rebuild_for_decision(self, record, key, need):
        plan = record['plan']
        if not record.get('rebuild_started'):
            ref = self.ev.latest('structure')
            requester = need.get('requester', 'solve') if isinstance(need, dict) else 'solve'
            has_candidate = bool(self.state.get('candidate'))
            if (not self.progress_guard() or ref not in self.state.get('structure_tool_failures', {}) or
                    (has_candidate and (self.state['round'] >= 1 or requester == 'check' and
                     not (plan.get('resolve') is True and plan.get('return_to') == 'solve')))):
                return {'ok': False, 'new_evidence': False, 'error': 'Rebuild requires a blocked structure and available rework. A checker must explicitly choose resolve=true, return_to=solve. Use supplemental observations or current evidence otherwise.'}
            record.update(rebuild_started=True, rebuild_source_ref=ref)
            self.save()
        ref = record['rebuild_source_ref']
        if self.ev.state['artifacts'][ref]['valid']:
            self.ev.invalidate([ref], 'strategy_rebuild_blocked_structure')
        if self.state.get('primary_evidence_ref') == ref:
            self.state.pop('primary_evidence_ref', None)
        # No answer is evaluated here. Dependent evidence is invalidated solely
        # because its source representation is being replaced.
        self.save()
        new_ref = self.structure(key)
        return {'evidence_ref': new_ref, 'execution': 'rebuilt', 'replaces': ref}

    def supplement_understanding(self, key):
        # The operation key makes recovery idempotent; an existing structure
        # alone never satisfies a newly assigned factual investigation.
        operations = self.state.setdefault('understanding_supplements', {})
        if key in operations:
            self.ev.get(operations[key])
            return {'evidence_ref': operations[key], 'execution': 'resumed_operation', 'primary': False}
        self.client.charge('auxiliary', key + ':supplement')
        context = self.context()
        context.update(understanding_mode='targeted_supplement', _strategy_interface='adaptive_understand_supplement')
        output = self.call('understand', key + '_supplement', context)
        if self.cfg['adaptive'].get('solver_progress_guard', False):
            for existing in self.ev.directory():
                if existing['kind'] == 'structure_observation' and self.ev.get(existing['evidence_ref'])['value'] == output:
                    operations[key] = existing['evidence_ref']
                    self.save()
                    return {'evidence_ref': existing['evidence_ref'], 'execution': 'duplicate_observation',
                            'new_evidence': False, 'primary': False, 'cache': True}
        parents = [self.ev.latest('original_image'), self.ev.latest('structure')]
        ref = self.ev.put('structure_observation', output, [p for p in parents if p], origin='model',
            metadata={'operation': key, 'coordinate_space': 'visual_observation_not_coordinate_mapping'})
        operations[key] = ref
        self.save()
        return {'evidence_ref': ref, 'execution': 'executed', 'primary': False}

    def decide(self, key, need):
        decisions = self.state.setdefault('strategy_decisions', {})
        if key not in decisions:
            if len(decisions) >= self.options.get('max_decisions', 4):
                return None
            context = self.context()
            context.update(evidence_need=need, routing_experience=[e for e in self.memory if e['kind'] == 'routing'],
                           available_roles=list(ROLES), mandatory_roles=['solve', 'check'],
                           previous_plan=self.state.get('strategy_plan'),
                           instruction='Choose optional roles from current evidence needs. No dataset labels, fixed type-to-path mapping, or guessed answers. Solve and check are mandatory. Existing evidence can be reused.')
            initial = key == 'r00_initial'
            if self.v2:
                context.update(_strategy_interface='adaptive_strategy_initial' if initial else 'adaptive_strategy_adjustment',
                    decision_kind='initial' if initial else 'adjustment', experience_catalog=self.memory,
                    requester=need.get('requester', 'solve') if isinstance(need, dict) else 'solve',
                    resolve_available=self.state['round'] == 0,
                    instruction='Assess question-specific error risks and expected role benefit. Readability alone never establishes reliability. Select applicable experience IDs by semantic conditions; omit irrelevant entries. Initial plans end solve/check; adjustments contain only optional roles and explicitly return to the requester or re-solve.')
            try:
                if self.options.get('routing_mode') == 'fixed':
                    from .strategy_guards import ROLE_QUESTIONS
                    fixed = self.options['fixed_roles']
                    optional = [r for r in fixed[:-2] if key.endswith('_repair') and
                        (r == 'understand' and self.state.get('repair', {}).get('target') in ('structure', 'add_structure') or
                         r == 'select' and self.state.get('repair', {}).get('target') in ('selection', 'add_selection'))]
                    roles = fixed if initial else optional
                    plan = {'roles': list(roles), 'tasks': {r: ROLE_QUESTIONS[r] for r in roles},
                            'reason': 'Predeclared fixed-route ablation; no model-based role scheduling.',
                            'experience_ids': {}, 'fixed_policy': True}
                    if not initial:
                        plan.update(return_to=context['requester'], resolve=False)
                else:
                    plan = self.call('strategy', key + '_strategy', context)
            except (ProtocolError, transport.ApiFailure) as exc:
                if isinstance(exc, transport.ApiFailure) and exc.fatal:
                    raise
                plan = {'roles': ['solve', 'check'], 'reason': 'Strategy communication failed; retain mandatory roles on existing evidence.',
                        'tasks': {'solve': 'Answer the original question using current evidence; flag unresolved evidence.',
                                  'check': 'Independently check the answer against original evidence; preserve uncertainty.'},
                        'fallback_error': str(exc)}
                if self.options.get('planned_supplements'):
                    plan['supplement_conditions'] = []
                if self.v2 and not initial:
                    plan.update(roles=[], return_to=context['requester'], resolve=False)
            decisions[key] = {'plan': plan, 'completed_roles': [], 'results': [],
                              'evidence_before': [e['evidence_ref'] for e in self.ev.directory()],
                              'kind': 'initial' if key == 'r00_initial' else 'adjustment', 'trigger': need}
            decisions[key]['observed_blocked_structure'] = (context.get('blocked_table_tools') or {}).get('blocked_structure_ref')
            if self.v2:
                allowed = {role: {e.get('id') for e in self.memory if
                    (e['kind'] == 'routing' if role == 'routing' else e['kind'] == 'role' and e['role'] == role)}
                    for role in (*ROLES, 'routing')}
                rejected = {}
                for role, ids in plan.get('experience_ids', {}).items():
                    rejected[role] = [i for i in ids if i not in allowed[role]]
                    plan['experience_ids'][role] = [i for i in ids if i in allowed[role]]
                decisions[key]['rejected_experience_ids'] = rejected
                decisions[key]['memory_sha256'] = self.options.get('memory_sha256')
            self.save()
        record = decisions[key]
        if self.v2 and record['kind'] == 'adjustment':
            previous = self.state.get('strategy_plan', {})
            self.state['strategy_plan'] = dict(record['plan'], tasks={**previous.get('tasks', {}), **record['plan'].get('tasks', {})})
        else:
            self.state['strategy_plan'] = record['plan']
        self.save()
        optional = record['plan']['roles'] if self.v2 and record['kind'] == 'adjustment' else record['plan']['roles'][:-2]
        for role in optional:
            if role in record['completed_roles']:
                continue
            op = key + '_' + role
            try:
                if role == 'understand':
                    if self.v2 and record['plan'].get('understanding_mode') == 'rebuild':
                        result = self.rebuild_for_decision(record, op, need)
                    elif self.v2 and self.ev.latest('structure'):
                        result = self.supplement_understanding(op)
                    else:
                        result = {'evidence_ref': self.structure(op), 'execution': 'executed'}
                else:
                    result = self.select(record['plan']['tasks'][role], op)
            except BudgetExceeded:
                raise
            except ValueError as exc:
                result = {'ok': False, 'error': str(exc)}
            record['results'].append({'role': role, 'result': result})
            record['completed_roles'].append(role)
            if result.get('evidence_ref') and result.get('primary', True):
                self.state['primary_evidence_ref'] = result['evidence_ref']
            self.save()
        # A selection plan is intent, not acquired evidence. Failed crops must
        # not reset the checker's no-progress counter by creating plan artifacts.
        new_refs = sorted({e['evidence_ref'] for e in self.ev.directory()
                           if e['kind'] not in ('selection', 'candidate')} - set(record['evidence_before']))
        self.state['strategy_execution'] = {'observations': record['results'],
                                             'new_evidence_refs': new_refs, 'new_evidence': bool(new_refs)}
        self.save()
        return dict(self.state['strategy_execution'], plan=record['plan'])

    def structure(self, key, rebuild=False):
        # Only a controller decision may introduce this role. Selection cannot.
        if key.endswith('_understand'):
            return super().structure(key, rebuild)
        ref = self.ev.latest('structure')
        if ref:
            return ref
        raise ValueError('No structure available. Selection cannot invoke understanding; report this evidence gap to the strategy agent.')

    def capability(self, output, key, owner):
        if self.options.get('simple_workflow'):
            from .simple_workflow import capability
            return capability(self, output, key, owner)
        if output.get('action') not in ('request_structure', 'request_selection'):
            return super().capability(output, key, owner)
        if self.options.get('planned_supplements'):
            from .planned_execution import execute
            return execute(self, output, key, owner)
        if key in self.state['requests']:
            return self.state['requests'][key]['result']
        fingerprint = transport.digest(json.dumps({'owner': owner, 'request': output,
            'evidence': self.ev.directory()}, sort_keys=True).encode())
        cache = self.state.setdefault('strategy_request_cache', {})
        if self.v2 and fingerprint in cache:
            result = dict(cache[fingerprint], reused_decision=True, new_evidence=False, new_evidence_refs=[])
        else:
            result = self.decide(key, {'requester': owner, 'request': output})
            if self.v2 and result is not None:
                cache[fingerprint] = deepcopy(result)
        if result is None:
            result = {'ok': False, 'error': 'Strategy decision budget exhausted. Use current evidence and state unresolved uncertainty.'}
        if self.v2:
            decision = result.get('plan', {})
            wants_resolve = decision.get('resolve', False)
            result['actual_return_to'] = owner
            if owner == 'check' and wants_resolve and not result.get('reused_decision'):
                if self.state['round'] == 0:
                    ref = self.state.get('candidate_ref')
                    if ref:
                        self.ev.invalidate([ref], 'strategy_requested_resolve')
                    self.state['history'].append({'round': 0, 'strategy_resolve': decision, 'prior_candidate': self.state.get('candidate')})
                    self.state['feedback'] = [{'observation': decision['reason'], 'source': 'strategy_adjustment_not_verified_fact'}]
                    self.state['strategy_resolve_pending'] = True
                    result['actual_return_to'] = 'solve'
                else:
                    result['resolve_denied'] = 'Single rework budget already used; checker must retain uncertainty.'
            elif decision.get('return_to', owner) != owner:
                result['return_correction'] = 'Evidence supplementation returns to requester unless checker requests an available re-solve.'
            # Full routing rationale can contain premature answer guesses. It
            # remains in strategy_decisions for audit, not downstream evidence.
            result.pop('plan', None)
        self.state['requests'][key] = {'owner': owner, 'action': output['action'], 'arguments': output.get('arguments', {}), 'result': result}
        self.state['last_tool_result'] = result
        self.record('strategy_routing', self.state['requests'][key], key)
        self.save()
        return result

    def strategy_repair(self, key):
        if self.options.get('planned_supplements'):
            from .planned_execution import repair
            return repair(self, key)
        repair = self.state['repair']
        self.state['feedback'] = repair['issues']
        if not repair.get('invalidation_complete'):
            target = repair['target']
            kinds = ('structure',) if target in ('structure', 'add_structure') else ('selection', 'extraction', 'crop', 'crop_set') if target in ('selection', 'add_selection') else ()
            refs = [e['evidence_ref'] for e in self.ev.directory() if e['kind'] in kinds or e['kind'] == 'candidate']
            if refs:
                self.ev.invalidate(refs, 'checker_confirmed_repair')
            self.state.pop('primary_evidence_ref', None)
            repair['invalidation_complete'] = True
            self.save()
        self.decide(key + '_repair', {'requester': 'solve' if self.v2 else 'check',
                                     'issue_source': 'check', 'confirmed_issues': repair['issues']})
        self.state.update(round=1, turn=0, phase='solve', candidate=None)
        self.state.pop('last_tool_result', None)
        self.save()

    def run(self):
        if not self.state.get('strategy_initialized') and self.state['phase'] != 'finished':
            self.decide('r00_initial', 'Choose the roles needed for this original question and image.')
            self.state.update(strategy_initialized=True, phase='solve', turn=0)
            self.save()
        result = super().run()
        result.update(execution_policy='strategy_controller_v2' if self.v2 else 'strategy_controller_v1', strategy_decisions=self.state.get('strategy_decisions', {}),
                      initial_route=self.state['strategy_decisions']['r00_initial']['plan']['roles'],
                      route_adjustments=[dict(key=k, **v) for k,v in self.state['strategy_decisions'].items() if k != 'r00_initial'])
        if self.options.get('maintain', True) and not result.get('communication_error'):
            result = self.maintain(result)
        transport.save_json(self.folder / 'result.json', result)
        return result

    def maintain(self, result):
        path = self.folder / 'strategy_memory.json'
        if path.exists():
            memory = transport.read_json(path)
        else:
            try:
                context = self.context()
                context.update(final_answer=result['answer'], effective_judgment=result.get('checker_output'),
                               decisions=self.state.get('strategy_decisions', {}),
                               feedback_status='checker_only_not_ground_truth', existing_memory=self.memory)
                context['historical_evidence'] = [dict(evidence_ref=ref, kind=item['kind'],
                    valid_for_solving=item['valid'], invalidation_reason=item.get('invalidation_reason'),
                    provenance_only=True) for ref, item in self.ev.state['artifacts'].items() if not item['valid']]
                context['rework_history'] = self.state['history']
                prompt = (Path(__file__).parent / 'prompts/adaptive/strategy_memory.txt').read_text(encoding='utf-8')
                compact = self.options.get('compact_maintenance', False)
                maintenance_cfg = self.cfg
                if compact:
                    from .compact_maintenance import build_context, call_config
                    context = build_context(self, result)
                    maintenance_cfg = call_config(self.cfg)
                    prompt = prompt.replace('You have the original question/image, actual role decisions, valid evidence and the final effective judgment.', 'You have the original question, execution summaries, evidence references and the final effective judgment, but no image or full table. Do not re-solve.')
                    prompt += '\nCOMPACT DELTA MODE: return at most two concise updates or an empty updates list. Do not paraphrase existing rules. No automatic promotion from candidate to validated strategy. This is an execution-based update, not a second visual review.'
                if self.options.get('simple_workflow'):
                    prompt = (Path(__file__).parent / 'prompts/adaptive/simple_memory.txt').read_text(encoding='utf-8')
                if self.options.get('durable_memory'):
                    prompt = (Path(__file__).parent / 'prompts/adaptive/durable_memory.txt').read_text(encoding='utf-8')
                if self.options.get('trajectory_memory'):
                    from .trajectory_memory import enrich
                    context = enrich(self, context)
                output = invoke('strategy', 'strategy_maintenance', self.row, context, maintenance_cfg, prompt,
                                self.client, self.folder, self.log_path, interface='adaptive_strategy_memory', attach_image=not compact)
                for entry in output['updates']:
                    if self.options.get('durable_memory'):
                        from .durable_memory import update_errors
                        errors = update_errors(entry, {e['id']: e for e in self.memory})
                        if errors:
                            raise ValueError('; '.join(errors))
                    for ref in entry['evidence_refs']:
                        # Historical failures are legitimate maintenance evidence,
                        # but remain invalid for solving and tool execution.
                        if not isinstance(ref, str) or ref not in self.ev.state['artifacts']:
                            raise ValueError('Unknown maintenance evidence reference: ' + str(ref))
                    entry['evidence_status'] = {ref: ('current' if self.ev.state['artifacts'][ref]['valid']
                        else 'historical_invalidated_provenance_only') for ref in entry['evidence_refs']}
                quarantined = []
                if self.v2:
                    from .strategy_guards import memory_risks
                    quarantined = [{'entry': e, 'risks': memory_risks(e)} for e in output['updates'] if memory_risks(e)]
                    output['updates'] = [e for e in output['updates'] if not memory_risks(e)]
                memory = {'status': 'candidate', 'updates': output['updates'], 'feedback_status': 'checker_only_not_ground_truth',
                          'quality_quarantine': quarantined,
                          'source_sample': self.row['id'], 'retrieved_trajectory_refs': [h['trajectory_ref'] for h in context.get('historical_trajectories', [])], 'validation_status': 'unvalidated', 'base_memory_sha256': transport.digest(json.dumps(self.memory, sort_keys=True).encode())}
                memory['version'] = transport.digest(json.dumps(memory, sort_keys=True).encode())
            except (ValueError, ProtocolError, transport.ApiFailure) as exc:
                memory = {'status': 'failed', 'error': str(exc), 'updates': []}
            transport.save_json(path, memory)
        # Role agents consume their own documents; routing experience belongs
        # to the strategy agent. The envelope above is provenance, not a shared
        # instruction list for every role to inspect.
        def owner(entry):
            source = entry
            if entry.get('action') in ('support', 'retire'):
                source = next((e for e in self.memory if e.get('id') == entry.get('experience_id')), {})
            return source.get('role') if source.get('kind') == 'role' else 'routing' if source.get('kind') == 'routing' else None
        for role in ROLES:
            transport.save_json(self.folder / 'strategy_memory' / (role + '.json'),
                                [e for e in memory['updates'] if owner(e) == role])
        transport.save_json(self.folder / 'strategy_memory' / 'routing.json',
                            [e for e in memory['updates'] if owner(e) == 'routing'])
        result.update(execution_policy='strategy_controller_v2' if self.v2 else 'strategy_controller_v1', strategy_decisions=self.state.get('strategy_decisions', {}),
                      strategy_memory=memory, agent_budgets=self.client.state)
        result['counts']['model_calls'] = len(self.client.state['calls'])
        result['strategy_maintenance_pending'] = False
        transport.save_json(self.folder / 'result.json', result)
        return result
