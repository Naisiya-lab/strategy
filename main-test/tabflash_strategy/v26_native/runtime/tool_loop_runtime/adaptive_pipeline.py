"""Persisted selection-first/solver-first execution with shared local capabilities."""
from copy import deepcopy
import json
import math
from pathlib import Path
import time

from table_tools import TableTools, ProgramError
from strategy_runtime.trace_store import TraceStore, trace_enabled
from . import transport
from .stages import invoke
from .protocol import ProtocolError
from .delivery import deliver, structure_checks, contract
from .adaptive_evidence import Evidence
from .adaptive_protocol import REQUESTS, argument_errors, decode_call


class BudgetExceeded(ValueError):
    pass


class CountedClient:
    """Charge actual role requests before dispatch, including failed/repair calls."""
    def __init__(self, client, folder, cfg):
        self.client, self.path = client, folder / 'adaptive_budget.json'
        self.limits = cfg['adaptive']
        self.state = transport.read_json(self.path) if self.path.exists() else {'calls': [], 'auxiliary': [], 'tools': []}

    def save(self):
        transport.save_json(self.path, self.state)

    def call(self, body, sid, stage, *, role):
        ceiling = self.limits['max_model_calls']
        if role != 'check' and stage != 'strategy_maintenance':
            ceiling -= self.limits['reserved_check_calls']
        if len(self.state['calls']) >= ceiling:
            raise BudgetExceeded('Model request budget exhausted; checker allowance reserved')
        record = {'role': role, 'stage': stage, 'request_sha256': transport.semantic_request_fingerprint(body), 'status': 'dispatched', 'time': transport.stamp()}
        self.state['calls'].append(record)
        self.save()
        try:
            raw = self.client.call(body, sid, stage, role=role)
        except BaseException:
            record['status'] = 'failed_or_unknown'
            self.save()
            raise
        record.update(status='returned', usage=raw.get('usage'), transport=raw.get('_transport', {}))
        cap = self.limits.get('empty_length_max_tokens')
        choices = raw.get('choices') or []
        if cap and choices and choices[0].get('finish_reason') == 'length':
            from .adaptive_protocol import response_text
            if not response_text(choices[0]['message']).strip():
                used = raw.get('_transport', {}).get('effective_max_tokens') or body.get('max_completion_tokens', body.get('max_tokens'))
                if used:
                    self.state.setdefault('role_output_limits', {})[role] = min(cap, used * 2)
                    record['empty_length_response'] = True
        self.save()
        return raw

    def charge(self, kind, key):
        records = self.state[kind]
        # Logical operations already charged can be resumed without resetting limits.
        if key in records:
            return
        limit = self.limits['max_auxiliary_requests' if kind == 'auxiliary' else 'max_tool_calls']
        if len(records) >= limit:
            raise BudgetExceeded(kind + ' budget exhausted')
        records.append(key)
        self.save()


class AdaptiveTask:
    def __init__(self, row, folder, cfg, prompts, client, log_path):
        self.row = {key: row[key] for key in ('id', 'question', 'image', 'image_sha256')}
        self.task_prompt_key = row["task_type"].removeprefix("OOD_")
        self.folder, self.cfg, self.prompts = Path(folder), cfg, prompts
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path, self.log_path = self.folder / 'adaptive_state.json', log_path
        self.ev = Evidence(self.folder)
        self.client = CountedClient(client, self.folder, cfg)
        self.trace = TraceStore(self.folder) if trace_enabled(cfg) else None
        self.state = transport.read_json(self.path) if self.path.exists() else {
            'phase': 'select' if cfg['execution_architecture'] == 'selection_first' else 'solve',
            'round': 0, 'turn': 0, 'path': [], 'history': [], 'artifacts': {},
            'feedback': [], 'requests': {}, 'seen': {}, 'candidate': None,
        }
        if not self.ev.latest('original_image'):
            self.ev.put('original_image', self.row, origin='source', metadata={'coverage': 'full_original_image'})
        self.save()

    def save(self):
        transport.save_json(self.path, self.state)

    def record(self, kind, data, stage='host'):
        if self.trace:
            parent = self.trace.latest()
            self.trace.record(kind, stage, 'host', data, parents=[parent] if parent else [])

    def context(self):
        context = {'task': self.row['question'], 'evidence_directory': self.ev.directory(),
                   'evidence_manifest': {'original_image': 'actual_attachment_set_by_request_builder',
                     'coverage': 'original_image', 'structure_is_visual_truth': False},
                   'repair_feedback': self.state['feedback']}
        # Derive delivery requirements from the original question, never from
        # dataset labels or reference answers. Keep internal wire JSON distinct.
        spec = contract(self.row['question'])
        context['final_answer_contract'] = spec
        if spec['answer_type']:
            example = {'answer': ['<answer string>']} if spec['answer_type'] == 'list' else {'answer': '<answer string>'}
            context['final_answer_delivery'] = {
                'required_final_response_shape': example,
                'internal_response_shape': {'answer': json.dumps(example, ensure_ascii=False)},
                'instruction': 'The internal answer string must contain the final response object required by the original task. Keep reasoning and evidence references outside that final object. Fill placeholders from evidence; do not copy them.'}
        # Keep only the current chosen evidence, rather than the whole tool history.
        ref = self.state.get('primary_evidence_ref')
        if ref:
            try:
                self.ev.get(ref)
            except ValueError:
                ref = None
        ref = ref or self.ev.latest('structure')
        # Image attachments still come from the selected image in state. A
        # crop supplements pixels; it must not replace valid text structure.
        if ref and self.ev.get(ref)['kind'] in ('crop', 'crop_set'):
            ref = self.ev.latest('structure') or ref
        context['primary_evidence_ref'] = ref
        if ref and self.ev.get(ref)['kind'] in ('extraction', 'structure'):
            item = self.ev.get(ref)
            context['current_evidence'] = self.ev.page(ref)
            if self.cfg.get('strategy_controller', {}).get('indexed_structure'):
                # Use the existing input budget for one complete annotated
                # structure before requiring additional evidence pages.
                serialized = json.dumps(item['value'], ensure_ascii=False)
                allowance = min(60000, self.cfg['adaptive']['max_context_bytes'] // 2)
                if len(serialized.encode('utf-8')) <= allowance:
                    context['current_evidence']['has_more'] = False
            if not context['current_evidence']['has_more']:
                context['subtables' if item['kind'] == 'extraction' else 'tables'] = item['value'].get('subtables', item['value'].get('tables', []))
                if item['kind'] == 'structure':
                    context['structure_annotations'] = {k: v for k, v in item['value'].items() if k != 'tables'}
                context.pop('current_evidence')
            context['evidence_manifest']['coverage'] = 'selected_regions' if item['kind'] == 'extraction' else 'full_recognized_tables'
        if self.state.get('last_tool_result'):
            context['tool_result'] = self.state['last_tool_result']
        context['remaining_budget'] = {
            'model_calls': max(0, self.cfg['adaptive']['max_model_calls'] - len(self.client.state['calls'])),
            'tool_calls': max(0, self.cfg['adaptive']['max_tool_calls'] - len(self.client.state['tools'])),
            'auxiliary_requests': max(0, self.cfg['adaptive']['max_auxiliary_requests'] - len(self.client.state['auxiliary']))}
        observations = []
        for key, request in self.state['requests'].items():
            result = request['result']
            if not key.startswith(f"r{self.state['round']:02d}_") or result.get('ok') is False or result.get('cache'):
                continue
            text = json.dumps(result, ensure_ascii=False)
            observations.append({'operation': key, 'action': request['action'], 'result_text': text[:2000],
                                 'truncated': len(text) > 2000, 'total_chars': len(text)})
        context['recent_observations'] = observations[-4:]
        return context

    def call(self, role, stage, context):
        frozen = self.folder / 'contexts' / (stage + '.json')
        if frozen.exists():
            context = transport.read_json(frozen)
        else:
            transport.save_json(frozen, context)
        self.state['active_call'] = {'role': role, 'stage': stage}
        self.save()
        primary = self.state.get('selected_image_ref') or self.state.get('primary_evidence_ref')
        if primary:
            try:
                self.ev.get(primary)
            except ValueError:
                primary = None
        attachments = []
        if role in ('solve', 'check') and primary and not context.get('original_image_only'):
            item = self.ev.get(primary)
            refs = item['value']['crop_refs'] if item['kind'] == 'crop_set' else [primary] if item['kind'] == 'crop' else []
            for ref in refs:
                crop = self.ev.get(ref)['value']
                attachments.append(dict(crop, evidence_ref=ref))
        if attachments:
            context = dict(context, _image_attachments=attachments,
                selected_image_regions=[{'evidence_ref': a['evidence_ref'], 'image_number': i+2,
                    'normalized_bbox': a['normalized_bbox'], 'purpose': a.get('purpose', 'Relevant evidence'),
                    'coordinate_space': 'original_image_normalized_not_table_rows'} for i,a in enumerate(attachments)])
        prompt = self.prompts[role]
        if role in ("select", "solve", "check"):
            hint = self.cfg["task_role_prompts"].get(self.task_prompt_key, {}).get(role)
            if hint:
                prompt += "\n" + hint
        output = invoke(role, stage, self.row, context, self.cfg, prompt, self.client,
                        self.folder, self.log_path, interface=context.get('_strategy_interface', 'adaptive_' + role), attach_image=True)
        self.expose_context(role, context)
        self.state['artifacts'][role] = stage + '.json'
        entry = {'role': role, 'stage': stage, 'round': self.state['round']}
        if entry not in self.state['path']:
            self.state['path'].append(entry)
        self.save()
        return output

    def structure(self, key, rebuild=False):
        ref = self.ev.latest('structure')
        if ref and not rebuild:
            return ref
        self.client.charge('auxiliary', key + ':structure')
        context = {'task': self.row['question'], 'instruction': 'Transcribe the COMPLETE original image to complete HTML tables. Do not solve the question or prescribe calculations.', 'repair_feedback': self.state['feedback']}
        if ref:
            context['previous_output'] = self.ev.page(ref)
        output = self.call('understand', key + '_understand', context)
        if self.cfg.get('strategy_controller', {}).get('indexed_structure'):
            from .indexed_structure import annotate
            output = annotate(output)
        return self.ev.put('structure', output, [self.ev.latest('original_image')], origin='model', metadata={'coverage': 'full_recognized_tables', 'coordinate_space': 'recognized_global_1based'})

    def service(self, ref=None):
        ref = ref or self.ev.latest('structure')
        if not ref:
            raise ValueError('Structure evidence is required; no coordinate mapping was invented')
        return TableTools(self.row['id'], self.ev.get(ref)['value'], state_dir=self.folder / 'tools')

    def progress_guard(self):
        return self.cfg.get('adaptive', {}).get('evidence_progress_guard', False)

    def expose_context(self, owner, context):
        if not self.progress_guard():
            return
        from .evidence_progress import expose
        pages = [context.get('current_evidence')] + context.get('supplemental_observations', [])
        for page in pages:
            if isinstance(page, dict) and isinstance(page.get('text'), str) and page.get('evidence_ref'):
                start = page.get('offset', 0)
                expose(self.state, owner, page['evidence_ref'], start, start + len(page['text']))
        ref = context.get('primary_evidence_ref')
        if ref and ('tables' in context or 'subtables' in context):
            value = self.ev.get(ref)['value']
            field = 'tables' if 'tables' in context else 'subtables'
            # Only mark complete serialized evidence when all of its fields
            # were actually provided, including structure annotations.
            supplied = dict(context.get('structure_annotations', {}), **{field: context[field]})
            if supplied == value:
                expose(self.state, owner, ref, 0, len(json.dumps(value, ensure_ascii=False)))

    def table_tool(self, role, name, args, key, ref=None):
        active_ref = ref or self.ev.latest('structure')
        blocked = self.state.setdefault('structure_tool_failures', {})
        if self.progress_guard() and active_ref in blocked:
            return dict(blocked[active_ref], blocked_structure_ref=active_ref, new_evidence=False,
                        cache={'reason': 'same_structure_cannot_build_grid'})
        try:
            service = self.service(ref)
        except ProgramError as exc:
            # Only deterministic construction errors qualify. Storage/resource/
            # service failures and bad query coordinates must remain retryable.
            if not self.progress_guard() or not active_ref or exc.code not in ('HTML_GRID_INVALID', 'INVALID_UNDERSTANDING'):
                raise
            result = {'ok': False, 'error': exc.record(), 'blocked_structure_ref': active_ref,
                      'new_evidence': False, 'instruction': 'This structure version cannot support table tools. Changing query coordinates cannot fix it. Ask strategy once to choose new evidence or rebuilding; original image remains available.'}
            blocked[active_ref] = result
            self.record('structure_tools_blocked', result, key)
            self.save()
            return result
        if name == 'inspect_cells':
            active_ref = ref or self.ev.latest('structure')
            tables = self.ev.get(active_ref)['value']['tables']
            ids = [t['id'] for t in tables]
            supplied = args.get('source_table_id')
            if supplied not in ids:
                # Only a reference to this exact current structure can stand in
                # for its sole table. Unknown/stale references are not guessed.
                try:
                    resolved = self.ev.resolve(supplied)
                except ValueError:
                    resolved = None
                if resolved == active_ref and len(ids) == 1:
                    self.record('table_reference_resolution', {'original': supplied, 'resolved_table_id': ids[0], 'structure_ref': active_ref}, key)
                    args = dict(args, source_table_id=ids[0])
                else:
                    return {'ok': False, 'error': {'code': 'AMBIGUOUS_TABLE' if resolved == active_ref else 'UNKNOWN_TABLE',
                        'message': 'Choose an exact source_table_id from current_tables; evidence_ref identifies an artifact, not a table.',
                        'supplied': supplied, 'structure_ref': active_ref, 'current_tables': ids}}
        self.client.charge('tools', key)
        args = dict(args, table_version=service.table_version)
        # Host selects tool permission. Solver may read the same recognized cells as checker.
        host_role = 'check' if name in ('list_tables', 'inspect_cells', 'map_coordinates') else 'select'
        result = service.call(host_role, name, args)
        if (name == 'inspect_cells' and result.get('ok') and
                self.cfg['adaptive'].get('distinct_cell_progress', False)):
            from .evidence_progress import expose_cells
            novel = expose_cells(self.state, role, active_ref, args['source_table_id'], args['positions'], key)
            result = dict(result, new_evidence=novel > 0, new_positions=novel)
            if not novel:
                result['progress_note'] = 'All queried positions were already observed by this role on this structure version; reordering or regrouping does not add evidence.'
        self.record('tool_execution', {'role': role, 'tool': name, 'arguments': args, 'response': result}, key)
        return result

    def crop(self, plan):
        from PIL import Image
        bounds = plan.get('bbox', plan.get('image_region_bbox')) or (plan.get('scope', {}).get('bbox') if isinstance(plan.get('scope'), dict) else None)
        if not isinstance(bounds, list) or len(bounds) != 4 or any(type(x) not in (int, float) for x in bounds):
            raise ValueError('Image region needs bbox [left,top,right,bottom] normalized to 0..1')
        left, top, right, bottom = bounds
        if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
            raise ValueError('Image bbox outside original image')
        with Image.open(self.row['image']) as image:
            width, height = image.size
            pixels = [int(left * width), int(top * height), min(width, math.ceil(right * width)), min(height, math.ceil(bottom * height))]
            identity = transport.digest(json.dumps([self.row['image_sha256'], pixels]).encode())[:20]
            path = self.folder / ('crop_' + identity + '.png')
            if not path.exists():
                image.crop(tuple(pixels)).save(path)
        return self.ev.put('crop', {'path': str(path.resolve()), 'sha256': transport.digest(path.read_bytes()), 'normalized_bbox': bounds, 'pixel_bbox': pixels, 'purpose': plan.get('purpose', 'Relevant evidence')}, [self.ev.latest('original_image')], metadata={'coordinate_space': 'image_pixels_not_table_coordinates'})

    def select(self, need, key):
        self.client.charge('auxiliary', key + ':selection')
        context = self.context()
        context['evidence_need'] = need
        plan = self.call('select', key + '_select', context)
        parent = self.ev.latest('structure') or self.ev.latest('original_image')
        selection = self.ev.put('selection', plan, [parent], origin='model')
        mode = plan['evidence_mode']
        if mode == 'original_image':
            self.state.pop('selected_image_ref', None)
            self.save()
            return {'selection_ref': selection, 'evidence_ref': self.ev.latest('original_image')}
        if mode == 'image_region':
            regions = plan.get('regions') or [plan]
            if len(regions) > 6:
                raise ValueError('At most 6 crop regions plus original image; reselect explicitly')
            refs = [self.crop(region) for region in regions]
            ref = self.ev.put('crop_set', {'crop_refs': refs}, [selection, *refs],
                metadata={'coverage': 'multiple_selected_image_regions', 'coordinate_space': 'original_image_pixels'}) if len(refs) > 1 else refs[0]
            self.state['selected_image_ref'] = ref
            self.save()
            return {'selection_ref': selection, 'evidence_ref': ref}
        structure = self.structure(key)
        if mode == 'full_structure':
            return {'selection_ref': selection, 'evidence_ref': structure}
        regions = plan.get('regions')
        scope = plan.get('scope')
        if not regions and isinstance(scope, dict) and all(k in scope for k in ('source_table_id', 'rows', 'columns')):
            regions = [dict(scope, id='requested_region')]
        # An explicit global region is never guessed from a text scope.
        if not regions:
            context = self.context()
            context.update(evidence_need=need, previous_plan=plan,
                           instruction='Resolve only the requested evidence scope to global recognized-table regions. Include regions [{id,source_table_id,rows:[first,last],columns:[first,last]}]. If unreliable, use full_structure.',
                           localization_reason='initial_plan_has_no_explicit_global_regions')
            catalog = self.table_tool('select', 'list_tables', {}, key + '_catalog')
            context['table_index'] = catalog
            plan = self.call('select', key + '_locate', context)
            selection = self.ev.put('selection', plan, [structure], origin='model', metadata={'reason': 'resolve_global_regions_after_structure'})
            if plan['evidence_mode'] == 'full_structure':
                return {'selection_ref': selection, 'evidence_ref': structure}
            regions = plan.get('regions')
            if not regions:
                raise ValueError('Localization returned no regions; full structure remains available')
        cache_key = None
        if self.cfg.get('strategy_controller', {}).get('evidence_contract'):
            cache_key = json.dumps([structure, sorted(set(json.dumps({k:v for k,v in r.items() if k != 'id'}, sort_keys=True) for r in regions))], sort_keys=True)
        cache = self.state.setdefault('extraction_request_cache', {}) if cache_key else {}
        response = cache.get(cache_key)
        if response is None:
            response = self.table_tool('select', 'extract_subtables', {'regions': regions}, key + '_extract')
            if cache_key and response.get('ok'):
                cache[cache_key] = response
                self.save()

        if not response['ok']:
            return {'ok': False, 'tool_response': response, 'evidence_ref': structure}
        ref = self.ev.put('extraction', response['data'], [structure, selection], metadata={'coverage': 'selected_regions', 'table_version': response['table_version'], 'coordinate_space': 'subtable_local_1based_with_source_mapping'})
        return {'selection_ref': selection, 'evidence_ref': ref}

    def capabilities(self, output, key, owner):
        if output.get('action') != 'tool_batch':
            return self.capability(output, key, owner)
        calls = output['tool_calls']
        limit = self.cfg['adaptive'].get('max_tool_calls_per_turn', 8)
        results = []
        # Execute in supplied order; dependencies must name existing evidence.
        # No speculative reordering or invented references to earlier results.
        for index, call in enumerate(calls):
            op = key + f'_call_{index:02d}'
            if op in self.state['requests']:
                result = self.state['requests'][op]['result']
            else:
                try:
                    if len(calls) > limit:
                        raise ValueError(f'Batch has {len(calls)} calls; limit is {limit}. Resubmit a smaller batch; none executed.')
                    ids = self.context().get('current_table_ids', []) if self.cfg.get('strategy_controller', {}).get('planned_supplements') else []
                    decoded = decode_call(call, bound_table_id=ids[0] if len(ids)==1 else None)
                    result = self.capability(decoded, op, owner)
                except (ValueError, ProtocolError) as exc:
                    result = {'ok': False, 'category': 'budget_exhausted' if isinstance(exc, BudgetExceeded) else 'tool_arguments', 'error': str(exc)}
                entry = self.state['requests'].setdefault(op, {'owner': owner, 'action': call.get('function', {}).get('name') if isinstance(call, dict) else None, 'arguments': None, 'result': result})
                entry['raw_tool_call'] = deepcopy(call)
                self.record('tool_call_dispatch', entry, op)
                self.save()
            results.append({'call_index': index, 'tool_call_id': call.get('id') if isinstance(call, dict) else None, 'result': result})
        batch = {'original_tool_calls': calls, 'assistant_content': output.get('assistant_content'), 'results': results,
                 'instruction': 'Use these results with the original task. Correct invalid parameters or clarify ambiguous references; do not treat a tool error as table evidence.'}
        self.state['last_tool_result'] = batch
        self.save()
        return batch

    def capability(self, output, key, owner):
        if key in self.state['requests']:
            result = self.state['requests'][key]['result']
            self.state['last_tool_result'] = result
            return result
        action, args = output['action'], output.get('arguments', {})
        identity = transport.digest(json.dumps({'action': action, 'args': args, 'structure': self.ev.latest('structure'), 'extraction': self.ev.latest('extraction'), 'valid_evidence': [e['evidence_ref'] for e in self.ev.directory()]}, sort_keys=True).encode())
        seen = str(self.state['round']) + ':' + owner + ':' + identity
        if seen in self.state['seen']:
            previous = self.state['requests'].get(self.state['seen'][seen])
            if previous is not None:
                result = deepcopy(previous['result'])
                # A repeated read returns the actual saved observation at no
                # additional tool cost. Failure feedback is also retained.
                result['cache'] = {'reused_from': self.state['seen'][seen], 'new_evidence': False}
                self.state['requests'][key] = {'owner': owner, 'action': action, 'arguments': args, 'result': result}
                self.state['last_tool_result'] = result
                self.record('capability_cache_hit', self.state['requests'][key], key)
                self.save()
                return result
        # Stable operation key survives interruption before a returned capability is checkpointed.
        try:
            problems = argument_errors(action, args)
            if problems:
                raise ValueError('; '.join(problems))
            if action == 'request_structure':
                previous_structure = self.ev.latest('structure')
                result = {'evidence_ref': self.structure(key), 'new_evidence': previous_structure is None}
            elif action == 'request_selection':
                result = self.select(args['need'], key)
            elif action == 'read_evidence':
                result = self.ev.page(self.ev.resolve(args['evidence_ref']), args.get('offset', 0), args.get('max_chars', 12000))
                if self.progress_guard():
                    from .evidence_progress import add_range, expose
                    start = result['offset']
                    previous = self.state.get('evidence_read_ranges', {}).get(owner, {}).get(result['evidence_ref'], [])
                    _, novel = add_range(previous, start, start + len(result['text']))
                    result.update(new_evidence=novel > 0, new_chars=novel,
                                  provided_range=[start, start + len(result['text'])])
                    if not novel:
                        result['cache'] = {'reason': 'range_already_provided_to_role', 'new_evidence': False}
                if not result.get('cache'):
                    self.client.charge('tools', key)
                if self.progress_guard():
                    expose(self.state, owner, result['evidence_ref'], start, start + len(result['text']))
            elif action == 'inspect_cells':
                result = self.table_tool(owner, action, args, key)
            elif action == 'map_coordinates':
                ref = self.ev.resolve(args.get('extraction_ref'))
                item = self.ev.get(ref)
                if item['kind'] != 'extraction':
                    raise ValueError('Coordinate conversion needs an extraction evidence reference')
                structure = next(p for p in item['parents'] if self.ev.get(p)['kind'] == 'structure')
                params = {k: v for k, v in args.items() if k != 'extraction_ref'}
                params['extraction_id'] = item['value']['extraction_id']
                result = self.table_tool(owner, action, params, key, structure)
            else:
                raise ValueError('Unknown capability')
        except (ValueError, ProgramError) as exc:
            if isinstance(exc, BudgetExceeded):
                raise
            result = {'ok': False, 'error': str(exc)}
        self.state['seen'][seen] = key
        self.state['requests'][key] = {'owner': owner, 'action': action, 'arguments': args, 'result': result}
        self.state['last_tool_result'] = result
        if result.get('evidence_ref'):
            self.state['primary_evidence_ref'] = result['evidence_ref']
        self.record('capability_result', self.state['requests'][key], key)
        self.save()
        return result

    def validate(self, candidate):
        candidate, delivery = deliver(self.row['question'], candidate)
        structure = self.ev.latest('structure')
        structural = structure_checks(self.row['question'], candidate['answer'], self.ev.get(structure)['value']) if structure else {'scope': 'not_checked_no_recognized_structure', 'issues': [], 'uncertainties': ['Visual answer has no recognized-table consistency check']}
        return candidate, {'delivery': delivery, 'structure': structural, 'semantic_validation': 'model_review_not_independent_ground_truth'}

    def record_check_progress(self, result, stage):
        self.record_role_progress('check', result, stage)

    def record_role_progress(self, role, result, stage):
        """Persist no-evidence streaks across retries/resume; never assess answers."""
        counted = self.state.setdefault(role + '_progress_stages', [])
        if stage in counted:
            return
        results = [r['result'] for r in result.get('results', [])] if 'results' in result else [result]
        progressed = any(r.get('ok') is not False and not r.get('cache') and r.get('new_evidence', True) for r in results)
        key = str(self.state['round'])
        streak = self.state.setdefault(role + '_no_progress', {})
        streak[key] = 0 if progressed else streak.get(key, 0) + 1
        counted.append(stage)
        self.save()

    def repair_plan(self, judgment):
        confirmed = []
        for issue in judgment.get('issues', []):
            if issue['certainty'] != 'confirmed' or not issue.get('observation', '').strip():
                continue
            refs = issue.get('evidence_refs', [])
            if not isinstance(refs, list) or not refs:
                continue
            try:
                for ref in refs:
                    self.ev.get(ref)
            except ValueError:
                continue
            confirmed.append(issue)
        rank = {'structure': 0, 'add_structure': 0, 'selection': 1, 'add_selection': 1, 'answer': 2}
        if self.cfg.get('strategy_controller', {}).get('simple_workflow'):
            from .simple_workflow import repair_target
            confirmed = [dict(i, repair=repair_target(self, i)) for i in confirmed]
        repairs = [i.get('repair') for i in confirmed if i.get('repair') in rank]
        if not repairs:
            return None
        return {'target': min(repairs, key=rank.get), 'issues': confirmed}

    def reference_problems(self, judgment):
        problems = []
        for index, issue in enumerate(judgment.get('issues', [])):
            if issue.get('certainty') != 'confirmed' or not issue.get('repair'):
                continue
            refs = issue.get('evidence_refs')
            if not isinstance(refs, list) or not refs:
                problems.append({'issue_index': index, 'error': 'Confirmed repair needs supporting evidence_refs; supply current exact IDs or revise certainty.'})
                continue
            for ref in refs:
                try:
                    self.ev.get(ref)
                except ValueError as exc:
                    problems.append({'issue_index': index, 'reference': ref, 'error': str(exc)})
        return problems

    def finish(self, termination, verification, error=None):
        candidate = self.state.get('candidate')
        evidence_status = 'current' if candidate else 'no_candidate'
        if candidate and self.state.get('candidate_ref'):
            try:
                self.ev.get(self.state['candidate_ref'])
            except ValueError:
                evidence_status = 'invalidated_prior_candidate_retained_for_audit'
        if candidate:
            candidate, validation = self.validate(candidate)
        else:
            validation = None
        result = {'id': self.row['id'], 'answer': candidate['answer'] if candidate else '', 'final': candidate,
                  'execution_status': ('budget_exhausted' if error and error.get('category') == 'budget_exhausted' else 'communication_failed' if error else 'rework_failed' if evidence_status.startswith('invalidated') else 'completed' if candidate else 'not_answered'),
                  'answer_evidence_status': evidence_status,
                  'verification_status': verification, 'termination_reason': termination,
                  'execution_architecture': self.cfg['execution_architecture'], 'execution_policy': 'adaptive_evidence_v1',
                  'answer_validation': validation, 'checker_output': self.state.get('effective_judgment'),
                  'communication_error': error, 'rework_used': self.state['round'] > 0,
                  'loop_history': self.state['history'], 'actual_execution_path': self.state['path'],
                  'capability_requests': list(self.state['requests'].values()), 'artifacts': self.state['artifacts'],
                  'capability_summary': [{'owner': r['owner'], 'action': r['action'], 'evidence_ref': r['result'].get('evidence_ref'), 'ok': r['result'].get('ok', True), 'error': r['result'].get('error')} for r in self.state['requests'].values()],
                  'evidence_directory': self.ev.directory(), 'candidate_ref': self.state.get('candidate_ref'),
                  'answer_origin': {'evidence_ref': self.state.get('candidate_ref')},
                  'counts': {'model_calls': len(self.client.state['calls']), 'auxiliary_requests': len(self.client.state['auxiliary']), 'tool_calls': len(self.client.state['tools']), 'rework_rounds': self.state['round']},
                  'seconds_this_session': round(time.monotonic() - self.started, 3),
                  'agent_budgets': self.client.state, 'completed_at': transport.stamp(),
                  'note': 'Checker judgment and recognized-table consistency are not independent accuracy.'}
        if self.cfg.get('path_diagnostic'):
            result['path_diagnostic'] = dict(self.cfg['path_diagnostic'], setup_error=self.state.get('path_setup_error'),
                note='Assigned initial path only; checker supplementation and rework use the common policy. Score initial and final answers separately.')
        if self.cfg.get('strategy_controller', {}).get('enabled', False):
            result.update(execution_policy='strategy_controller_v1', strategy_decisions=self.state.get('strategy_decisions', {}),
                          strategy_maintenance_pending=self.cfg['strategy_controller'].get('maintain', True) and not error)
        self.record('final_answer', result, 'completed')
        transport.save_json(self.folder / 'result.json', result)
        if error and error.get('retryable'):
            self.state['resume_phase'] = self.state['phase']
        self.state['phase'] = 'finished'
        self.save()
        return result

    def run(self):
        if self.state['phase'] == 'finished':
            if self.cfg.get('_retry_protocol_errors') and self.state.get('resume_phase'):
                self.state['phase'] = self.state.pop('resume_phase')
                self.save()
            else:
                return transport.read_json(self.folder / 'result.json')
        while True:
            phase, round_, turn = self.state['phase'], self.state['round'], self.state['turn']
            key = f'r{round_:02d}_{phase}_{turn:02d}'
            if phase == 'select':
                try:
                    result = self.select('Determine evidence needed to answer the original question.', key)
                except (ValueError, ProgramError) as exc:
                    if isinstance(exc, BudgetExceeded):
                        raise
                    result = {'ok': False, 'error': str(exc), 'fallback': 'full_original_image_and_any_valid_structure'}
                self.state.update(phase='solve', turn=0, last_tool_result=result)
                if result.get('evidence_ref'):
                    self.state['primary_evidence_ref'] = result['evidence_ref']
            elif phase == 'solve':
                context = self.context()
                context['capability_requests_allowed'] = (self.cfg['execution_architecture'] == 'solver_first' or self.cfg.get('strategy_controller', {}).get('enabled', False))
                final_required = self.cfg['adaptive'].get('solver_progress_guard', False) and (
                    self.state.get('solve_no_progress', {}).get(str(round_), 0) >= 2 or
                    context['remaining_budget']['model_calls'] <= self.cfg['adaptive']['reserved_check_calls'] + 1)
                if final_required:
                    context.update(solver_finish_required=True, capability_requests_allowed=False,
                        completion_instruction='No new evidence has been obtained or the solver allowance is ending. Submit your best supported final response now using available evidence, and state unresolved uncertainty. Do not request more tools or infer that existing structure is correct because no further investigation is available.')
                output = self.call('solve', key, context)
                if output.get('action') in REQUESTS or output.get('action') == 'tool_batch':
                    if final_required:
                        self.record('solver_finalization_unresolved', {'output': output}, key)
                        return self.finish('solver_finalization_unresolved', 'uncertain')
                    if self.cfg['execution_architecture'] != 'solver_first' and not self.cfg.get('strategy_controller', {}).get('enabled', False):
                        self.state['last_tool_result'] = {'ok': False, 'error': 'Selection-first solver submits an answer from current evidence; checker can request additional evidence.'}
                    else:
                        result = self.capabilities(output, key + '_aux', 'solve')
                        if self.cfg['adaptive'].get('solver_progress_guard', False):
                            self.record_role_progress('solve', result, key)
                    self.state['turn'] += 1
                else:
                    if self.cfg.get('strategy_controller', {}).get('simple_workflow'):
                        from .simple_workflow import handoff
                        try:
                            output = handoff(self, output)
                        except BudgetExceeded:
                            raise
                        except (ValueError, KeyError, TypeError, ProgramError) as exc:
                            count = self.state.setdefault('handoff_errors', {}).get(str(round_), 0)
                            if count >= 1 or final_required:
                                return self.finish('answer_handoff_unresolved', 'uncertain')
                            self.state['handoff_errors'][str(round_)] = count + 1
                            self.state['last_tool_result'] = {'ok': False, 'error': str(exc),
                                'previous_answer': output, 'instruction': 'Correct only the explicit mapping/serialization request. Do not invent coordinates or change factual values.'}
                            self.state['turn'] += 1
                            self.save()
                            continue
                    candidate, validation = self.validate(output)
                    # Conservatively record all currently visible evidence as dependencies.
                    parents = [e['evidence_ref'] for e in self.ev.directory() if e['kind'] != 'candidate']
                    ref = self.ev.put('candidate', candidate, parents, origin='model', metadata={'round': round_, 'stage': key})
                    self.state.update(candidate=candidate, candidate_ref=ref, validation=validation, phase='check', turn=0)
                    self.state.pop('last_tool_result', None)
            elif phase == 'check':
                context = self.context()
                final_required = (context['remaining_budget']['model_calls'] <= 3 or
                                  self.state.get('check_no_progress', {}).get(str(round_), 0) >= 2)
                context['checker_finish_required'] = final_required
                if final_required:
                    context['completion_instruction'] = 'Use the original image and available observations to return a final judgment now. No further tools. Return uncertain for unresolved evidence; do not invent support or mark passed merely because the budget is ending.'
                context.update(candidate=self.state['candidate'], candidate_ref=self.state['candidate_ref'], deterministic_checks=self.state['validation'])
                solver_record = transport.read_json(self.folder / self.state['artifacts']['solve'])
                context['evidence_manifest']['solver_image_input'] = {name: solver_record.get(name) for name in ('stage', 'image_attached', 'image_count')}
                # Refresh consistency checks if checker obtained additional structure.
                _, context['deterministic_checks'] = self.validate(self.state['candidate'])
                output = self.call('check', key, context)
                if output.get('action') in REQUESTS or output.get('action') == 'tool_batch':
                    if final_required:
                        self.record('checker_finalization_unresolved', {'output': output, 'reason': 'tools_requested_after_final_judgment_required'}, key)
                        return self.finish('checker_finalization_unresolved', 'uncertain')
                    result = self.capabilities(output, key + '_aux', 'check')
                    self.record_check_progress(result, key)
                    if self.state.pop('strategy_resolve_pending', False):
                        self.state.update(phase='solve', round=1, turn=0, candidate=None)
                        self.state.pop('last_tool_result', None)
                        self.save()
                        continue
                    self.state['turn'] += 1
                else:
                    effective = deepcopy(output)
                    problems = self.reference_problems(output)
                    clarification_key = str(round_)
                    used = self.state.setdefault('reference_clarifications', {}).get(clarification_key, 0)
                    if problems and used < 2 and not final_required:
                        self.state['reference_clarifications'][clarification_key] = used + 1
                        self.state['last_tool_result'] = {'category': 'reference_clarification', 'previous_judgment': output,
                            'errors': problems, 'instruction': 'Reassess using original task, image and current evidence_directory. Supply exact supporting references; if not supported, revise certainty. Do not invent evidence.'}
                        self.record('reference_clarification', self.state['last_tool_result'], key)
                        self.state['turn'] += 1
                        self.save()
                        continue
                    delivery_errors = context['deterministic_checks']['delivery']['errors']
                    if delivery_errors:
                        effective['status'] = 'needs_revision'
                        effective['issues'] += [{'observation': error, 'certainty': 'confirmed', 'source_stage': 'solve', 'repair': 'answer', 'evidence_refs': [self.state['candidate_ref']]} for error in delivery_errors]
                    # Recognized-table conflicts remain explicit even if model says passed.
                    if context['deterministic_checks']['structure']['issues'] and effective['status'] == 'passed':
                        effective['status'] = 'uncertain'
                        effective['unresolved_program_conflicts'] = context['deterministic_checks']['structure']['issues']
                    self.state['effective_judgment'] = effective
                    self.state['history'].append({'round': round_, 'judgment': output, 'effective_judgment': effective})
                    self.record('check_routing', {'judgment': output, 'effective_judgment': effective}, key)
                    self.save()
                    if effective['status'] == 'passed':
                        return self.finish('checker_passed', 'passed')
                    repair = self.repair_plan(effective)
                    if round_ >= 1 or not repair:
                        return self.finish('rework_budget_exhausted' if round_ else 'checker_without_confirmed_repair', effective['status'])
                    self.state.update(phase='repair', repair=repair, turn=0)
            elif phase == 'repair':
                if self.cfg.get('strategy_controller', {}).get('enabled', False):
                    finished = self.strategy_repair(key)
                    if finished is not None:
                        return finished
                    continue
                plan = self.state['repair']
                self.state['feedback'] = plan['issues']
                target = plan['target']
                if 'invalidation_targets' not in plan:
                    if target in ('structure', 'add_structure'):
                        refs = [self.ev.latest('structure')] if self.ev.latest('structure') else []
                    elif target in ('selection', 'add_selection'):
                        refs = [e['evidence_ref'] for e in self.ev.directory() if e['kind'] in ('selection', 'extraction', 'crop')]
                    else:
                        refs = []
                    plan['invalidation_targets'] = refs
                    self.save()
                if not plan.get('invalidation_complete'):
                    if plan['invalidation_targets']:
                        self.ev.invalidate(plan['invalidation_targets'], 'checker_confirmed_repair')
                    plan['invalidation_complete'] = True
                    self.state.pop('primary_evidence_ref', None)
                    self.save()
                if target in ('structure', 'add_structure'):
                    self.structure(key + '_repair')
                    # Preserve earlier evidence scope by rerunning evidence selection in both architectures.
                    self.state['next_after_repair'] = 'select'
                elif target in ('selection', 'add_selection'):
                    self.state['next_after_repair'] = 'select'
                else:
                    self.state['next_after_repair'] = 'solve'
                ref = self.state.get('candidate_ref')
                if ref and self.ev.state['artifacts'][ref]['valid']:
                    self.ev.invalidate([ref], 'answer_rework')
                self.state.update(round=1, turn=0, phase=self.state.pop('next_after_repair'), candidate=None)
                self.state.pop('last_tool_result', None)
            else:
                raise ValueError('Unknown persisted phase: ' + phase)
            self.save()


def run_sample(row, sample_dir, cfg, prompts, client, log_path):
    task_type = AdaptiveTask
    if cfg.get('strategy_controller', {}).get('enabled', False):
        from .strategy_controller import StrategyTask
        task_type = StrategyTask
    if cfg.get('path_diagnostic'):
        from .path_diagnostic import PathDiagnosticTask
        task_type = PathDiagnosticTask
    task = task_type(row, sample_dir, cfg, prompts, client, log_path)
    task.started = time.monotonic()
    try:
        return task.run()
    except BudgetExceeded as exc:
        return task.finish('budget_exhausted', 'uncertain', {'message': str(exc), 'category': 'budget_exhausted', 'retryable': False})
    except (ProtocolError, transport.ApiFailure) as exc:
        if isinstance(exc, transport.ApiFailure) and exc.fatal:
            raise
        return task.finish('communication_repair_exhausted', 'communication_failed', {'message': str(exc), 'category': 'communication_failed', 'retryable': True})
