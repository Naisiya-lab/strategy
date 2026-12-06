"""Controlled initial-path interventions; checking/rework stay identical."""
from copy import deepcopy

from .adaptive_pipeline import AdaptiveTask, BudgetExceeded
from .protocol import ProtocolError
from table_tools import ProgramError


PATHS = {
    'full': (True, True),
    'without_selection': (True, False),
    'without_understanding': (False, True),
    'direct': (False, False),
}


class PathDiagnosticTask(AdaptiveTask):
    def __init__(self, row, folder, cfg, prompts, client, log_path):
        assignment = cfg['path_diagnostic']['path']
        if assignment not in PATHS:
            raise ValueError('Unknown diagnostic path')
        if cfg.get('strategy', {}).get('enabled') or cfg.get('online_strategy', {}).get('enabled'):
            raise ValueError('Path diagnosis must not change strategies concurrently')
        super().__init__(row, folder, cfg, deepcopy(prompts), client, log_path)
        self.use_understanding, self.use_selection = PATHS[assignment]
        if not self.state.get('path_setup_done') and self.state['phase'] != 'finished':
            self.state['phase'] = 'diagnostic_setup'
            self.save()

    def structure(self, key, rebuild=False):
        if self.state['phase'] == 'diagnostic_setup' and not self.use_understanding:
            raise ValueError('Initial-path assignment disables understanding; selector must use original_image or image_region')
        return super().structure(key, rebuild)

    def call(self, role, stage, context):
        original = self.prompts[role]
        if role == 'select' and self.state['phase'] == 'diagnostic_setup' and not self.use_understanding:
            self.prompts[role] += '\nFor this controlled initial path no structure model is available. Choose original_image or image_region only; image_region requires a normalized bbox. Do not request HTML or assume indexed coordinates.'
        if role == 'solve':
            context = dict(context, capability_requests_allowed=False,
                           initial_path_instruction='Answer from the supplied evidence and original image. Initial auxiliary stages are assigned by the experiment; submit an answer. The common checker may later obtain additional evidence.')
        try:
            return super().call(role, stage, context)
        finally:
            self.prompts[role] = original

    def capabilities(self, output, key, owner):
        if owner == 'solve':
            result = {'ok': False, 'error': 'Initial-path intervention: submit an answer from available evidence; checker may obtain missing evidence later.'}
            self.state['last_tool_result'] = result
            self.save()
            return result
        return super().capabilities(output, key, owner)

    def run(self):
        if self.state['phase'] == 'finished' and self.cfg.get('_retry_protocol_errors') and self.state.get('resume_phase') == 'diagnostic_setup':
            self.state['phase'] = self.state.pop('resume_phase')
            self.save()
        if self.state['phase'] == 'diagnostic_setup':
            if self.use_understanding:
                self.state['primary_evidence_ref'] = self.structure('r00_path_understand')
                self.save()
            if self.use_selection:
                try:
                    result = self.select('Select evidence needed for the original question.', 'r00_path_select')
                except (ValueError, ProgramError) as exc:
                    if isinstance(exc, (BudgetExceeded, ProtocolError)):
                        raise
                    result = {'ok': False, 'error': str(exc), 'fallback': 'original_image_and_any_current_structure'}
                self.state['last_tool_result'] = result
                if result.get('evidence_ref'):
                    self.state['primary_evidence_ref'] = result['evidence_ref']
                if result.get('ok') is False:
                    self.state['path_setup_error'] = result
            self.state.update(path_setup_done=True, phase='solve', turn=0)
            self.save()
        return super().run()
