"""CPU-only behavioral tests; no fake model output enters experiment results."""
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

from backend import unpack
from experiment import BASE, digest, prepare_manifest, read, save
from gateway import Pool, serve
from launch import parser, validate


def fake_worker(conn, gpu, cfg, log):
    conn.send(('ready', None))
    try:
        while True:
            request = conn.recv()
            if request is None:
                return
            time.sleep(0.03)
            conn.send(('ok', {'gpu': gpu, 'request': request}))
    except EOFError:
        pass


class Tests(unittest.TestCase):
    def test_gpu_defaults_and_overrides(self):
        args = parser().parse_args([])
        self.assertEqual(validate(args), ['v20', 'v22'])
        self.assertEqual(args.v20_gpus, ['0', '1'])
        self.assertEqual(args.v22_gpus, ['2', '3'])
        args = parser().parse_args(['--version', 'v22', '--gpus', '4,6,7'])
        validate(args)
        self.assertEqual(args.v22_gpus, ['4', '6', '7'])
        with self.assertRaises(ValueError):
            validate(parser().parse_args(['--v22-gpus', '1,2']))

    def test_message_order_and_tools(self):
        encoded = 'data:image/png;base64,' + base64.b64encode(b'image').decode()
        body = {'messages': [{'role': 'system', 'content': 'exact system'},
                             {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': encoded}},
                                                         {'type': 'text', 'text': 'question'},
                                                         {'type': 'image_url', 'image_url': {'url': encoded}}]},
                             {'role': 'user', 'content': 'repair'}],
                'tools': [{'function': {'name': 'read_evidence', 'parameters': {'type': 'object'}}}]}
        system, question, images = unpack(body)
        self.assertTrue(system.startswith('exact system'))
        self.assertIn('read_evidence', system)
        self.assertEqual(images, [b'image', b'image'])
        self.assertEqual(question, '[Attached image 1]\nquestion\n[Attached image 2]\n\nrepair')
        self.assertEqual(unpack({'messages': [{'role': 'user', 'content': 'text only'}]})[2], [])

    def test_lazy_manifest_and_audit(self):
        from experiment import audit_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.fixture(root)
            (root / 'images/img1.png').unlink()
            args.task_balanced = True
            manifest = prepare_manifest(args)
            rows = read(manifest)
            self.assertEqual(len(rows), 12)
            self.assertTrue(all('image_sha256' not in row for row in rows))
            self.assertEqual(sum(bool(row['image_lookup_error']) for row in rows), 1)
            self.assertEqual(audit_manifest(manifest), 1)
            self.assertEqual(len(read(manifest.parent / 'data_audit.json')['errors']), 12)

    def test_pool_and_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = Pool(['0', '1'], {}, tmp, factory=fake_worker)
            server = serve(pool, 0)
            try:
                def request(i):
                    req = urllib.request.Request(f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                                                 data=json.dumps({'id': i}).encode(), method='POST')
                    with urllib.request.urlopen(req) as response:
                        return json.load(response)
                with ThreadPoolExecutor(4) as executor:
                    results = list(executor.map(request, range(8)))
                self.assertEqual({r['gpu'] for r in results}, {'0', '1'})
                self.assertEqual([r['request']['id'] for r in results], list(range(8)))
            finally:
                pool.close()
                server.shutdown()
                server.server_close()
            self.assertTrue(all(not proc.is_alive() for _, proc in pool.slots))

    def fixture(self, root):
        (root / 'images').mkdir()
        rows = []
        for i in range(12):
            (root / 'images' / f'img{i}.png').write_bytes(b'image' + str(i).encode())
            rows.append(dict(item_id=f'sample_{i}', image_id=f'img{i}', input=f'question{i}',
                             output='SECRET_GOLD', task_type='TQA', dataset_name='A' if i < 6 else 'B'))
        save(root / 'annotation.json', rows)
        (root / 'source').mkdir()
        (root / 'source' / 'inference.py').write_text('# fixture', encoding='utf-8')
        save(root / 'model' / 'config.json', {})
        return parser().parse_args(['--data-root', str(root), '--annotation', 'annotation.json',
                                   '--source-path', str(root / 'source'), '--model-path', str(root / 'model'),
                                   '--output-root', str(root / 'outputs'), '--limit', '12', '--check-only'])

    def test_manifest_is_shared_label_free_and_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            manifest = prepare_manifest(args)
            rows = read(manifest)
            self.assertNotIn('SECRET_GOLD', manifest.read_text())
            self.assertEqual([r['dataset_name'] for r in rows[:4]], ['A', 'B', 'A', 'B'])
            stamp = manifest.stat().st_mtime_ns
            self.assertEqual(prepare_manifest(args), manifest)
            self.assertEqual(manifest.stat().st_mtime_ns, stamp)
            args.limit = 11
            with self.assertRaises(ValueError):
                prepare_manifest(args)

    def test_both_frozen_runners_resume_and_batch_barrier(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            manifest = prepare_manifest(args)
            for arm in ('v20', 'v22'):
                payload = dict(vars(args), arm=arm, manifest=str(manifest))
                command = [sys.executable, str(BASE / 'arm.py'), json.dumps(payload)]
                first = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(first.returncode, 0, first.stderr)
                second = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(second.returncode, 0, second.stderr)
                # GPU topology can change on resume without changing the experiment.
                payload[arm + '_gpus'] = ['7']
                changed = subprocess.run([sys.executable, str(BASE / 'arm.py'), json.dumps(payload)], capture_output=True, text=True)
                self.assertEqual(changed.returncode, 0, changed.stderr)
                frozen = read(Path(args.output_root) / arm / args.run / 'config.json')['config']
                self.assertEqual(set(frozen['models'].values()), {'TabFlash-4B'})
                self.assertEqual(frozen['max_tokens']['solve'], 4096 if arm == 'v20' else 8192)
                self.assertEqual(frozen['strategy_controller']['memory'], [])
                self.assertNotIn('paired_supplement', frozen)
                script = '''
import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from tool_loop_runtime.controller_batches import ControllerBatches
root=Path(sys.argv[2]); rows=json.loads((root/'selected.json').read_text()); cfg=json.loads((root/'config.json').read_text(encoding='utf8'))['config']
manager=ControllerBatches(root,cfg,rows)
snapshot=manager.snapshot(0,rows[:10]); assert snapshot['memory']==[]
assert manager.snapshot(0,rows[:10])==snapshot
assert manager.commit(snapshot) is None
from tool_loop_runtime.adaptive_protocol import errors
from tool_loop_runtime.strategy_guards import memory_risks
assert errors('adaptive_check_evidence',dict(status='passed',issues=[],checked_facts=['brief actual check with source location']))
assert not errors('adaptive_check_evidence',dict(status='passed',issues=[],checked_facts=['Candidate 42 matches total 42 in the 2019 column.']))
assert 'identical_do_and_avoid' in memory_risks({'do':'check evidence','avoid':'Check evidence'})
from tool_loop_runtime.tabflash_formats import decode
from tool_loop_runtime.protocol import decode_with_audit, ProtocolError
def unpack(text, role='strategy_evidence', previous=None):
    return decode(text, 'adaptive_'+role, 'tagged', decode_with_audit,previous)[0]
p=json.loads((root/'prompts_snapshot.json').read_text(encoding='utf8'))
assert 'one item per requested target' in p['check']
assert cfg['tabflash_plan_format']=='json_examples'
sys.path.insert(0,str(Path(sys.argv[1]).parents[1]/'routing_study'))
from run import prompt as study_prompt, EXAMPLES, example
assert p['strategy']==study_prompt('json_examples')
from tool_loop_runtime.stages import _format_request
base={'messages':[dict(role='system',content=p['strategy']),dict(role='user',content='original task with image')]}
retry=_format_request(base,'adaptive_strategy_evidence',p['strategy'],'bad output',['bad plan'],plan_mode='json_examples')
assert retry['messages'][:2]==base['messages']
assert json.loads(retry['messages'][-1]['content'])==dict(instruction='Return the complete strategy plan in the assigned format. The original task is for solve. Preserve any valid decisions.',previous_output='bad output',interface_error='bad plan')
from unittest.mock import patch
from tool_loop_runtime.strategy_controller import StrategyTask
from tool_loop_runtime.adaptive_pipeline import AdaptiveTask
rr=dict(rows[0],image_sha256='test',task_type='OOD_TSD')
t=StrategyTask(rr,root/'prompt_probe',cfg,p,None,root/'probe.log')
for role in ('select','solve','check','strategy','understand'):
    with patch('tool_loop_runtime.adaptive_pipeline.invoke',side_effect=RuntimeError('wire-stop')) as wire:
        try: AdaptiveTask.call(t,role,'probe_'+role,{})
        except RuntimeError as e: assert str(e)=='wire-stop'
        sent=wire.call_args.args[5]
        assert sent == p[role]+(('\\n'+cfg['task_role_prompts']['TSD'][role]) if role in ('select','solve','check') else '')
for idx,ex in enumerate(EXAMPLES):
    test_task=StrategyTask(rr,root/('route_'+str(idx)),cfg,p,None,root/'probe.log')
    plan=decode(example('json',ex),'adaptive_strategy_evidence','json_examples',decode_with_audit)[0]
    calls=[]
    with patch.object(test_task,'call',return_value=plan), patch.object(test_task,'structure',side_effect=lambda *a: calls.append('understand') or 'structure_ref'), patch.object(test_task,'select',side_effect=lambda *a: calls.append('select') or {'ok':True}):
        test_task.decide('r00_initial',{})
    assert calls==ex[0] and test_task.state['strategy_plan']['roles']==ex[0]+['solve','check']
assert p['select'].startswith('Your job is to choose the subtable the solver needs')
assert ('identify the relevant extent using the original image' in p['select']) == (cfg['workflow_revision']['version']=='v22')
case=json.loads(next(line for line in p['select'].splitlines() if line.startswith('{"evidence_mode":"structured_region"')))
selected=decode_with_audit(json.dumps(case),'adaptive_select_explicit')[0]
assert len(selected['regions'])==3 and [r['rows'] for r in selected['regions']]==[[1,1],[4,4],[9,9]]
assert 'task_type' not in t.row and 'dataset_name' not in t.row
assert ('Use th for clear headers' in p['understand']) == (cfg['workflow_revision']['version']=='v22')

assert len(cfg['task_role_prompts'])==9 and all(set(x)=={'select','solve','check'} for x in cfg['task_role_prompts'].values())
assert unpack('ROUTE: none\\nREASON: Image is sufficient')['roles']==['solve','check']
assert unpack('REASON: inspect border',previous='ROUTE: select\\nSELECT: inspect boundary\\nKIND: image_crop')['roles']==['select','solve','check']
assert unpack(json.dumps(dict(optional_roles=[],reason='clear',tasks={})))['roles']==['solve','check']
for bad in ('REASON: sufficient','ROUTE: none\\nROUTE: select','42','ROUTE: select\\nSELECT: inspect header\\nKIND: structured_region\\nREASON: compare'):
    try: unpack(bad)
    except ProtocolError: pass
    else: raise AssertionError(bad)
item=dict(target='total',candidate='42',observed='42',location='last row',judgment='match')
def review(status,issues):
    return unpack(json.dumps(dict(items=[item],status=status,issues=issues)), 'check_evidence')
assert review('passed',[])['items']==[item]
item.update(judgment='mismatch',observed='24')
try: review('passed',[])
except ProtocolError: pass
else: raise AssertionError('contradictory pass')
issue=dict(observation='total differs',certainty='confirmed',repair='answer',source_stage='solve',evidence_refs=['candidate-1'])
assert review('needs_revision',[issue])['issues']==[issue]
assert unpack(json.dumps(dict(action='read_evidence',arguments={})), 'check_evidence')['action']=='read_evidence'
try: manager.snapshot(1,rows[10:])
except FileNotFoundError: pass
else: raise AssertionError('advanced incomplete batch')
'''
                result = subprocess.run([sys.executable, '-c', script, str(BASE / 'frozen' / arm),
                                         str(Path(args.output_root) / arm / args.run)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_frozen_sources_and_python39_syntax(self):
        for arm, files in read(BASE / 'frozen_sources.json').items():
            for name, expected in files.items():
                self.assertEqual(digest((BASE / 'frozen' / arm / name).read_bytes()), expected, name)
        for path in BASE.rglob('*.py'):
            if 'runs' not in path.parts:
                ast.parse(path.read_text(encoding='utf-8'), feature_version=(3, 9))


if __name__ == '__main__':
    unittest.main()
