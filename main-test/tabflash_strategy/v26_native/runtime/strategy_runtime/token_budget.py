"""Local chat-template token accounting with pinned assets; no runtime downloads.

Counts are exact for the frozen local tokenizer/template, not proof of a remote
server's preprocessing. Multimodal inputs deliberately remain unmeasured here.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import hashlib
import json
import re

from .storage import digest

ASSETS = {'tokenizer.json', 'tokenizer_config.json', 'config.json', 'vocab.json',
          'merges.txt', 'special_tokens_map.json', 'chat_template.jinja'}
PACKAGES = ('transformers', 'tokenizers', 'jinja2', 'markupsafe', 'huggingface-hub')


def asset_hashes(folder):
    folder = Path(folder).resolve()
    paths = list(folder.iterdir())
    if any(not p.is_file() or p.name not in ASSETS for p in paths):
        raise ValueError('Tokenizer directory must contain only declared tokenizer/config assets')
    result = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if not {'tokenizer.json', 'tokenizer_config.json'} <= result.keys():
        raise ValueError('Fast tokenizer assets are required')
    return result


def build_manifest(folder, *, model, revision, template_kwargs=None):
    if not model or not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Explicit served model label and immutable source revision required')
    manifest = {'schema': 'local_chat_tokenizer_v1', 'model': model, 'revision': revision,
                'files': asset_hashes(folder), 'packages': {p: version(p) for p in PACKAGES},
                'template_kwargs': template_kwargs or {}}
    validate_assets(folder, manifest)
    return manifest


def validate_assets(folder, manifest):
    if set(manifest) != {'schema', 'model', 'revision', 'files', 'packages', 'template_kwargs'} or manifest['schema'] != 'local_chat_tokenizer_v1':
        raise ValueError('Invalid tokenizer manifest')
    if not re.fullmatch(r'[0-9a-f]{40}', manifest['revision']):
        raise ValueError('Immutable tokenizer revision required')
    if asset_hashes(folder) != manifest['files']:
        raise ValueError('Tokenizer assets changed from frozen manifest')
    if manifest['packages'] != {p: version(p) for p in PACKAGES}:
        raise ValueError('Tokenizer dependency versions changed')
    kwargs = manifest['template_kwargs']
    if not isinstance(kwargs, dict) or set(kwargs) & {'messages','conversation','tokenize','add_generation_prompt',
        'return_tensors','return_dict','continue_final_message','padding','truncation','max_length',
        'tokenizer_kwargs','return_attention_mask','return_token_type_ids','return_assistant_tokens_mask',
        'tools','documents','chat_template'}:
        raise ValueError('Invalid template keyword overrides')


@lru_cache(maxsize=8)
def load_tokenizer(folder, manifest_json):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError('A fast tokenizer with an explicit chat template is required')
    return tokenizer


def validate_budget(cfg, role):
    spec = cfg.get('context', {}).get('token_budgets', {}).get(role)
    if spec is None:
        return None
    required = {'local_dir', 'manifest', 'context_window', 'safety_margin'}
    if not required <= set(spec) or set(spec) - required - {'max_strategy_tokens'}:
        raise ValueError('Token budget requires local_dir, manifest, context_window and safety_margin')
    if type(spec['context_window']) is not int or spec['context_window'] < 1 or type(spec['safety_margin']) is not int or spec['safety_margin'] < 0:
        raise ValueError('Invalid token context window or safety margin')
    if 'max_strategy_tokens' in spec and (type(spec['max_strategy_tokens']) is not int or spec['max_strategy_tokens'] < 0):
        raise ValueError('Strategy token allowance must be a nonnegative integer')
    manifest = spec['manifest']
    if cfg['models'][role] != manifest['model']:
        raise ValueError('Token counter model label differs from execution model')
    declared = cfg.get('role_apis', {}).get(role, {}).get('model_revision')
    if declared != manifest['revision']:
        raise ValueError('Execution model revision must match frozen tokenizer revision')
    validate_assets(spec['local_dir'], manifest)
    return spec


def freeze_token_budgets(cfg):
    if cfg.get('experiment', {}).get('mode') == 'baseline' and cfg.get('context', {}).get('token_budgets'):
        raise ValueError('Local text-only token budgets cannot be used for the image baseline')
    for role in cfg.get('context', {}).get('token_budgets', {}):
        if role not in ('understand', 'select', 'solve', 'check', 'strategy'):
            raise ValueError('Unknown role in token budget')
        validate_budget(cfg, role)


def validate_maintenance_budget(cfg):
    spec = cfg.get('maintenance', {}).get('token_budget')
    if spec is None:
        return None
    if 'max_strategy_tokens' in spec or 'max_evidence_tokens' not in spec:
        raise ValueError('Maintenance token budget requires its own max_evidence_tokens')
    limit = spec['max_evidence_tokens']
    if type(limit) is not int or limit < 0:
        raise ValueError('Maintenance evidence token allowance must be a nonnegative integer')
    counter = {k: v for k, v in spec.items() if k != 'max_evidence_tokens'}
    validate_budget(dict(cfg, context={'token_budgets': {'solve': counter}}), 'solve')
    return spec


def measure_request(request, spec):
    manifest = spec['manifest']
    validate_assets(spec['local_dir'], manifest)
    if request.get('model') != manifest['model']:
        raise ValueError('Request model differs from token counter')
    reserved = request.get('max_completion_tokens', request.get('max_tokens'))
    if type(reserved) is not int or reserved < 1:
        raise ValueError('Token accounting requires an explicit positive output reservation')
    result = {'basis': 'frozen_local_chat_template', 'manifest_sha256': digest(manifest),
              'revision': manifest['revision'], 'provider_verified': False,
              'context_window': spec['context_window'], 'reserved_output_tokens': reserved,
              'safety_margin': spec['safety_margin'], 'input_tokens': None}
    messages = request.get('messages', [])
    for message in messages:
        content = message.get('content')
        if not isinstance(content, (str, list)) or set(message) - {'role', 'content'}:
            return dict(result, status='unmeasured_message_format')
        if isinstance(content, list) and any(part.get('type') != 'text' for part in content):
            return dict(result, status='unmeasured_multimodal')
    if (request.get('tools') or request.get('documents') or
        any(name in request for name in ('chat_template', 'add_generation_prompt', 'continue_final_message',
                                         'add_special_tokens', 'thinking', 'reasoning_effort')) or
        request.get('chat_template_kwargs', manifest['template_kwargs']) != manifest['template_kwargs']):
        return dict(result, status='unmeasured_template_override')
    tokenizer = load_tokenizer(str(Path(spec['local_dir']).resolve()), json.dumps(manifest, sort_keys=True))
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False,
                                           truncation=False, padding=False,
                                           **manifest['template_kwargs'])
    if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
        raise ValueError('Unexpected tokenizer result')
    count = len(tokens)
    pieces = [m['content'] for m in messages if isinstance(m['content'], str)]
    pieces += [p['text'] for m in messages if isinstance(m['content'], list) for p in m['content']]
    content_count = sum(len(tokenizer.encode(text, add_special_tokens=False)) for text in pieces)
    return dict(result, input_tokens=count, content_tokens_separately_encoded=content_count,
                template_and_boundary_delta=count-content_count, image_tokens=0,
                template_sha256=digest(tokenizer.chat_template),
                status='within_limit' if count + reserved + spec['safety_margin'] <= spec['context_window'] else 'source_exceeds_limit')
