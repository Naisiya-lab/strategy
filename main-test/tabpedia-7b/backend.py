"""TabPedia official model and image preprocessing; no gold answers enter prompts."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import json
import tempfile
from types import SimpleNamespace


class Backend:
    def __init__(self, cfg):
        if cfg.get('protocol') != 'official-mmtab-v2':
            raise ValueError('Use protocol official-mmtab-v2 and a new output directory')
        if cfg.get('max_tokens') != 3000:
            raise ValueError('Official Eval.predict fixes max_new_tokens at 3000')
        import torch
        from mmengine.config import Config
        from xtuner.registry import BUILDER
        self.torch = torch
        self.cfg = cfg
        code = Path(cfg['code_path']).resolve()
        sys.path.insert(0, str(code))
        os.chdir(code)
        spec = importlib.util.spec_from_file_location('tabpedia_official_eval', code / 'eval/eval_TabPedia.py')
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        # Remove unused training-only imports from the released inference config.
        source = (code / 'tools/configs/Internlm2_7b_chat_TabPedia.py').read_text()
        tree = ast.parse(source)
        excluded = set()
        names = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('xtuner'):
                excluded.update(range(node.lineno, node.end_lineno + 1))
                names.update(a.asname or a.name for a in node.names)
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        if names & used:
            raise ValueError('Official config now uses training imports; adaptation must be reviewed')
        source = ''.join(line for i, line in enumerate(source.splitlines(True), 1) if i not in excluded)
        config = Config.fromstring(source, '.py')
        config.tokenizer.pretrained_model_name_or_path = cfg['llm_path']
        config.model.llm.pretrained_model_name_or_path = cfg['llm_path']
        config.model.high_res_visual_encoder.pretrained_model_name_or_path = cfg['donut_path']
        config.model.low_res_visual_encoder.pretrained_model_name_or_path = cfg['clip_path']
        config.global_image_processor.pretrained_model_name_or_path = cfg['clip_path']
        config.model.tokenizer = config.tokenizer
        self.tokenizer = BUILDER.build(config.tokenizer)
        self.tokenizer.add_tokens(config.special_tokens, special_tokens=False)
        # The frozen CLIP may be omitted from the fine-tuned checkpoint.
        # Validate its separate pretrained weights before allowing that omission.
        from transformers import CLIPVisionModel
        clip, clip_info = CLIPVisionModel.from_pretrained(
            cfg['clip_path'], torch_dtype=torch.bfloat16,
            local_files_only=True, output_loading_info=True)
        if (clip_info.get('missing_keys') or clip_info.get('mismatched_keys')
                or clip_info.get('error_msgs')):
            raise ValueError('Independent CLIP weights incomplete: ' + str(clip_info))
        allowed_clip_keys = {'low_res_visual_encoder.' + k for k in clip.state_dict()}
        if not config.model.freeze_low_res_visual_encoder:
            allowed_clip_keys = set()
        config.model.low_res_visual_encoder = clip
        self.model = official.TabPediaModel(**config.model)
        state = torch.load(cfg['model_path'], map_location='cpu')
        # Refuse a partially loaded baseline rather than silently scoring random weights.
        result = self.model.model.load_state_dict(state, strict=False)
        print('missing keys:', result.missing_keys, flush=True)
        print('unexpected keys:', result.unexpected_keys, flush=True)
        disallowed = sorted(set(result.missing_keys) - allowed_clip_keys)
        if disallowed or result.unexpected_keys:
            raise ValueError('Checkpoint mismatch outside verified frozen CLIP: '
                             + repr({'missing': disallowed, 'unexpected': result.unexpected_keys}))
        print('Verified frozen CLIP keys supplied independently:',
              len(result.missing_keys), flush=True)
        del state
        self.model.eval().cuda()
        self.official = official
        self.config = config
        # Keep the validated loader above; use the upstream inference method itself.
        self.evaluator = object.__new__(official.Eval)
        self.evaluator.model = self.model
        self.evaluator.tokenizer = self.tokenizer
        # The outer worker owns progress/ETA; suppress only the inner one-item bar.
        official.tqdm = lambda iterable: iterable
        self.scratch = tempfile.TemporaryDirectory(prefix='tabpedia-official-')
        self.args = SimpleNamespace(eval_samples=1, all_processes=1, process_id=0,
            device='cuda', repetition_penalty=cfg['repetition_penalty'],
            save_path=str(Path(self.scratch.name) / 'prediction.json'))
        empty = Path(self.scratch.name) / 'input.json'
        empty.write_text('[]', encoding='utf-8')
        self.dataset = official.TabPedia_dataset(
            args=self.args, json_file_path=str(empty), image_folder='',
            tokenizer=self.tokenizer, image_processor=config.image_processor,
            high_res_size=[config.high_res_image_height, config.high_res_image_width],
            global_image_processor=config.global_image_processor,
            split='test', phase='finetune', prompt_template=config.prompt_template)

    def predict(self, row):
        from PIL import Image
        if row.get('official_task') != 'Table_VQA':
            raise ValueError('No reviewed official task mapping for this sample')
        with Image.open(row['image']) as im:
            width, height = im.size
        image = Path(row['image']).resolve()
        # The upstream dataset requires answers, but they never enter q_input_ids.
        # Supply an empty placeholder; do not read benchmark reference answers.
        self.dataset.json_data = [dict(task='Table_VQA', questions=[row['question']],
            answers=[''], width=width, height=height, img_dir=str(image.parent), image=image.name)]
        sample = self.dataset[0]
        batch = self.official.tabpedia_collate_fn([sample])
        detail = {'official_task': 'Table_VQA', 'protocol': 'official-mmtab-v2'}
        original = self.model.generate
        def capture(*a, **kw):
            output = original(*a, **kw)
            count = kw['input_ids'].shape[1]
            generated = output[0, count:].tolist()
            budget = kw['generation_config'].max_new_tokens
            detail.update(generated_token_ids=generated, prompt_tokens=count,
                input_token_ids=kw['input_ids'][0].tolist(),
                requested_max_tokens=budget, effective_max_tokens=budget,
                generation_config=kw['generation_config'].to_dict(),
                finish_reason='length' if len(generated) >= budget and
                (not generated or generated[-1] != self.tokenizer.eos_token_id) else 'stop')
            return output
        self.model.generate = capture
        try:
            self.evaluator.predict(args=self.args, dataloader=[batch])
        finally:
            self.model.generate = original
        results = json.loads(Path(self.args.save_path).read_text(encoding='utf-8'))
        if len(results) != 1 or results[0]['img_name'] != image.name:
            raise ValueError('Official prediction/sample mismatch')
        return results[0]['pred'], detail
