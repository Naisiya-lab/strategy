"""Lazy CUDA backend. This module can be imported on a CPU-only machine."""
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile


def unpack(body):
    systems, turns, images = [], [], []
    for message in body['messages']:
        role, content = message['role'], message.get('content', '')
        if role not in ('system', 'user'):
            raise ValueError('This frozen runtime expects system/user messages only')
        if isinstance(content, str):
            text = content
        else:
            parts = []
            for part in content:
                if part['type'] == 'text':
                    parts.append(part['text'])
                elif part['type'] == 'image_url':
                    url = part['image_url']['url']
                    if not url.startswith('data:image/') or ';base64,' not in url:
                        raise ValueError('Only embedded image data is accepted; no network retrieval')
                    images.append(base64.b64decode(url.split(';base64,', 1)[1], validate=True))
                    parts.append(f'[Attached image {len(images)}]')
                else:
                    raise ValueError('Unsupported content part')
            text = '\n'.join(parts)
        (systems if role == 'system' else turns).append(text)
    if body.get('tools'):
        systems.append('Available capability schemas follow. To request ONE capability, return exactly '
                       '{"action":"<function name>","arguments":{...}} as JSON. '
                       'Only use names/arguments allowed by these schemas. Otherwise follow the original '
                       'role output format. Do not claim a tool was executed.\n' +
                       json.dumps(body['tools'], ensure_ascii=False))
    return '\n\n'.join(systems), '\n\n'.join(turns), images


class Backend:
    def __init__(self, cfg):
        import sys
        sys.path.insert(0, cfg['source_path'])
        import torch
        from transformers import AutoTokenizer
        from inference import split_model, load_image
        from internvl.model.internvl_chat import InternVLChatModel, InternVLChatConfig
        from internvl.conversation import get_conv_template
        self.torch, self.load_image, self.template = torch, load_image, get_conv_template
        self.cfg = cfg
        if torch.cuda.device_count() != 1:
            raise ValueError('Each model worker must see exactly one GPU')
        torch.manual_seed(cfg['seed'])
        path = cfg['model_path']
        self.model = InternVLChatModel.from_pretrained(
            path, config=InternVLChatConfig.from_pretrained(path, local_files_only=True),
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_flash_attn=True,
            trust_remote_code=True, local_files_only=True, device_map=split_model('InternVL2_5-4B')).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True,
                                                      use_fast=False, local_files_only=True)
        self.last_generation = {}
        # Record actual token counts at the language-model boundary, after visual pruning.
        original = self.model.language_model.generate
        def observed_generate(*args, **kwargs):
            inputs = kwargs.get('input_ids')
            length = inputs.shape[-1] if inputs is not None else kwargs['inputs_embeds'].shape[1]
            maximum = int(kwargs['max_new_tokens'])
            context = int(getattr(self.model.config.llm_config, 'max_position_embeddings', 32768))
            if length + maximum > context:
                raise ValueError(f'Context overflow: {length}+{maximum}>{context}; input was not truncated')
            output = original(*args, **kwargs)
            generated = output.shape[-1] - (length if inputs is not None else 0)
            eos = kwargs.get('eos_token_id', [])
            eos = [eos] if isinstance(eos, int) else eos
            stopped = int(output[0, -1]) in eos if output.shape[-1] else False
            self.last_generation = dict(prompt_tokens=int(length), completion_tokens=int(generated),
                                        finish_reason='stop' if stopped or generated < maximum else 'length')
            return output
        self.model.language_model.generate = observed_generate

    def __call__(self, body):
        torch, tokenizer, model = self.torch, self.tokenizer, self.model
        system, question, images = unpack(body)
        if '<image>' in question or '<IMG_CONTEXT>' in question:
            raise ValueError('Reserved image marker in input text')
        maximum = body.get('max_tokens')
        if type(maximum) is not int or maximum <= 0:
            raise ValueError('Positive max_tokens required')
        options = dict(max_new_tokens=maximum, do_sample=False)
        patch_counts = []
        with torch.inference_mode(), tempfile.TemporaryDirectory(prefix='tabflash_request_') as tmp:
            if images:
                pixels = []
                for i, data in enumerate(images):
                    path = Path(tmp) / f'image_{i}.png'
                    path.write_bytes(data)
                    tensor, _, _ = self.load_image(str(path), max_num=self.cfg['max_dynamic_patch'])
                    pixels.append(tensor)
                    patch_counts.append(int(tensor.shape[0]))
                if len(images) > 1:
                    offset, mapping = 0, []
                    for i, count in enumerate(patch_counts):
                        mapping.append(f'Attached image {i+1}: input tiles {offset+1}..{offset+count}')
                        offset += count
                    question = ('The visual input contains the following images as ordered tile groups '
                                '(tile ranges are before pruning). The first image is the primary image; '
                                'additional images follow evidence_manifest.additional_images order.\n' +
                                '\n'.join(mapping) + '\n\n' + question)
                pixels = torch.cat(pixels).to(dtype=torch.bfloat16, device='cuda')
                model.system_message = system
                # Official implementation has one visual slot. Keep each image's dynamic
                # tiles intact, concatenate groups, and explicitly record global pruning.
                with contextlib.redirect_stdout(io.StringIO()):
                    answer, _, _, _ = model.chat(tokenizer, pixels, '<image>\n' + question, options,
                                                 drop_rate=self.cfg['drop_rate'], drop_method=self.cfg['drop_method'],
                                                 q_cond_off=self.cfg['q_cond_off'],
                                                 prune_norm_layer_idx=self.cfg['prune_norm_layer_idx'])
                del pixels
            else:
                # Official chat/generate dereference pixel_values even in text-only mode.
                # Use the SAME loaded language model, same conversation template and system.
                conv = self.template(model.template)
                conv.system_message = system
                conv.append_message(conv.roles[0], question)
                conv.append_message(conv.roles[1], None)
                inputs = tokenizer(conv.get_prompt(), return_tensors='pt')
                device = model.language_model.get_input_embeddings().weight.device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                output = model.language_model.generate(**inputs, **options,
                    eos_token_id=tokenizer.convert_tokens_to_ids(conv.sep.strip()))
                answer = tokenizer.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                answer = answer.split(conv.sep.strip())[0].strip()
        usage = dict(self.last_generation)
        finish_reason = usage.pop('finish_reason')
        usage['total_tokens'] = usage['prompt_tokens'] + usage['completion_tokens']
        return dict(model='TabFlash-4B', choices=[dict(index=0, message=dict(role='assistant', content=answer),
                    finish_reason=finish_reason)], usage=usage,
                    tabflash=dict(image_count=len(images), patches_per_image=patch_counts,
                                  image_sha256=[hashlib.sha256(x).hexdigest() for x in images],
                                  multi_image_policy=self.cfg['multi_image'], tool_policy=self.cfg['tools']))
