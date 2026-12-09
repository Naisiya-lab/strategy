"""Bind released strategies to the execution conditions actually validated.

Service addresses and output directories are deployment details. Model identities,
declared revisions, prompts, generation options and executable behavior are not.
"""
from __future__ import annotations

from copy import deepcopy

from .storage import digest

BEHAVIOR_FIELDS = ('models','max_tokens','selector_input','communication','tools','loop',
                   'agent_limits','context','context_budget_adaptation','thinking','reasoning_effort','stream')
STRATEGY_CODE = {'context.py','learning_views.py','library.py','compatibility.py','storage.py','trace_store.py','token_budget.py'}


def execution_binding(cfg, prompts, implementation):
    code={}
    for path,sha in implementation.items():
        path=path.replace('\\','/')
        if (path.startswith(('tool_loop_runtime/','table_tools/')) or
            (path.startswith('strategy_runtime/') and path.split('/')[-1] in STRATEGY_CODE) or
            path.startswith('third_party/harness2/')):
            code[path]=sha
    if not code:raise ValueError('Validated execution implementation hashes are missing')
    profiles={role:{k:deepcopy(profile.get(k)) for k in ('model_revision','request_options','output_limit_parameter')}
              for role,profile in cfg.get('role_apis',{}).items()}
    legacy_profiles={name:{k:deepcopy(v) for k,v in cfg.get(name,{}).items() if k not in ('endpoint','key_env','require_key')}
                     for name in ('selector_api','solver_api') if name in cfg}
    return {'schema':'execution_binding_v1',
            'behavior':{field:deepcopy(cfg.get(field)) for field in BEHAVIOR_FIELDS},
            'provider_profiles':profiles,'legacy_provider_profiles':legacy_profiles,
            'prompts_sha256':digest(prompts),'implementation_sha256':code,
            'strategy_limits':{key:cfg.get('strategy',{}).get(key) for key in ('max_items','max_utf8_bytes')}}


def current_binding(cfg):
    from tool_loop_runtime.runner import code_files, prompt_map, BASE
    from .validation import file_hash
    return execution_binding(cfg,prompt_map(cfg),{str(path.relative_to(BASE)):file_hash(path) for path in code_files()})
