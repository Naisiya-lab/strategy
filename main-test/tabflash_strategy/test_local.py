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
root=Path(sys.argv[2]); rows=json.loads((root/'selected.json').read_text()); cfg=json.loads((root/'config.json').read_text())['config']
manager=ControllerBatches(root,cfg,rows)
snapshot=manager.snapshot(0,rows[:10]); assert snapshot['memory']==[]
assert manager.snapshot(0,rows[:10])==snapshot
assert manager.commit(snapshot) is None
from tool_loop_runtime.adaptive_protocol import errors
from tool_loop_runtime.strategy_guards import memory_risks
assert errors('adaptive_check_evidence',dict(status='passed',issues=[],checked_facts=['brief actual check with source location']))
assert not errors('adaptive_check_evidence',dict(status='passed',issues=[],checked_facts=['Candidate 42 matches total 42 in the 2019 column.']))
assert 'identical_do_and_avoid' in memory_risks({'do':'check evidence','avoid':'Check evidence'})
assert 'checked_facts' in (root/'prompts_snapshot.json').read_text()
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
