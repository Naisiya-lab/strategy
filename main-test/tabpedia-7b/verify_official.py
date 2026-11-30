"""Run official main on three bundled QA examples; capture generation inputs unchanged."""
import argparse, ast, hashlib, importlib.util, json, os, sys
from pathlib import Path
from types import SimpleNamespace

root = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['official', 'adapter'])
args = ap.parse_args()
cfg = json.loads((root / 'config.json').read_text())
code = Path(cfg['code_path']).resolve()
out = root / 'outputs/official_compare_v2'
out.mkdir(parents=True, exist_ok=True)
os.chdir(code)
sys.path.insert(0, str(code))
import torch
from transformers import PreTrainedModel
from mmengine.config import Config
spec = importlib.util.spec_from_file_location('official_compare_eval', code / 'eval/eval_TabPedia.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
# Capture, without modifying, tensors and generation arguments reaching generate.
original = PreTrainedModel.generate
calls = []
def capture(self, *a, **kw):
    record = {}
    for name in ('input_ids', 'attention_mask', 'high_res_image', 'low_res_image'):
        tensor = kw.get(name)
        if tensor is not None:
            t = tensor.detach().cpu().contiguous()
            record[name] = {'shape': list(t.shape), 'dtype': str(t.dtype),
                'sha256': hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()}
            if name == 'input_ids': record['input_token_ids'] = t.tolist()
    record['generation'] = {k: (v.to_dict() if hasattr(v, 'to_dict') else v)
        for k,v in kw.items() if k not in ('input_ids','attention_mask','high_res_image','low_res_image')}
    result = original(self, *a, **kw)
    record['output_token_ids'] = result.detach().cpu().tolist()
    calls.append(record)
    (out / (args.mode + '_trace.json')).write_text(json.dumps(calls, indent=2, default=str))
    return result
PreTrainedModel.generate = capture
source = (code / 'tools/configs/Internlm2_7b_chat_TabPedia.py').read_text()
tree = ast.parse(source)
remove = set()
for node in tree.body:
    if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('xtuner'):
        remove.update(range(node.lineno, node.end_lineno+1))
source = ''.join(s for i,s in enumerate(source.splitlines(True),1) if i not in remove)
# Change only component paths in a separate config file.
paths = {'CLIP_L_224px_pretrained_pth': cfg['clip_path'],
         'llm_name_or_path': cfg['llm_path'], 'donut_pretrained_pth': cfg['donut_path']}
lines = source.splitlines(True)
for node in reversed(ast.parse(source).body):
    if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
        name=node.targets[0].id
        if name in paths: lines[node.lineno-1:node.end_lineno]=[f'{name} = {paths[name]!r}\n']
config_path = out / 'official_config.py'
config_path.write_text(''.join(lines))
rows = json.loads((code / 'samples/json/Table_QA.json').read_text())[:3]
for row in rows:
    assert (code / row['img_dir'] / row['image']).is_file(), row['image']
import random
import numpy as np
random.seed(cfg['seed'])
np.random.seed(cfg['seed'])
torch.manual_seed(cfg['seed'])
if args.mode == 'official':
    official_args = SimpleNamespace(model_name_or_path=cfg['model_path'],
        config=str(config_path), jsonl_file_path=str(code / 'samples/json/Table_QA.json'),
        save_path=str(out/'official_answers.json'), eval_samples=3, process_id=0,
        all_processes=1,batch_size=1,device='cuda',repetition_penalty=cfg['repetition_penalty'])
    # Run official loading, dataset, collator, prediction and decoding unchanged.
    module.main(official_args)
else:
    from backend import Backend
    backend = Backend(cfg)
    results=[]
    for row in rows:
        # Use the exact official task question construction to isolate the adapter.
        answer, detail = backend.predict({'question':row['questions'][0],
                    'official_task':'Table_VQA',
                    'image':str(code/row['img_dir']/row['image'])})
        results.append({'img_name':row['image'],'pred':answer,'detail':detail})
        (out/'adapter_answers.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
print('Saved:',out)
