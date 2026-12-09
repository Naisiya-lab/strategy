import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).parent/'runtime'))
import async_learning as a


class StreamTests(unittest.TestCase):
    def test_delayed_publish_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(id=str(i),question='Count rows') for i in range(25)]
            cfg = {'strategy_controller':{}}
            s = a.Stream(root, rows, 10)
            def finish(i):
                p = root/'samples'/str(i)/'result.json'
                a.transport.save_json(p, {'answer':'42'})
                s.received(str(i))
            entered, release = threading.Event(), threading.Event()
            merge = a.dm.merge
            def slow(*args):
                entered.set()
                if not release.wait(5): raise TimeoutError()
                return merge(*args)
            with patch.object(a.dm,'merge',slow):
                for i in reversed(range(10)): finish(i)
                self.assertTrue(entered.wait(2))
                binding = s.bind(rows[10],root/'samples/10',cfg)['strategy_controller']
                self.assertEqual(binding['batch_index'],0)
                a.transport.save_json(root/'samples/10/strategy_binding.json',binding)
                for i in range(10,21): finish(i)
                s.received('10')
                release.set()
                s.close()
            self.assertEqual(s.head[0],2)
            self.assertEqual(s.order[:10],list(map(str,reversed(range(10)))))
            self.assertEqual(s.bind(rows[21],root/'samples/21',cfg)['strategy_controller']['batch_index'],2)
            self.assertEqual(s.bind(rows[10],root/'samples/10',cfg)['strategy_controller']['batch_index'],0)
            # Terminal result written just before interruption, callback not persisted.
            a.transport.save_json(root/'samples/21/result.json', {'answer':'42'})
            recovered = a.Stream(root,rows,10)
            recovered.schedule()
            recovered.close()
            self.assertEqual(recovered.order, s.order+['21'])
            self.assertEqual(recovered.head[0],2)
            self.assertEqual(len(list(recovered.folder.glob('*.gz'))),1)

    def test_failure_keeps_old_head(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            row=dict(id='s',question='Q')
            s=a.Stream(root,[row],1)
            a.transport.save_json(root/'samples/s/result.json',{})
            with patch.object(a.dm,'merge',side_effect=ValueError('broken')):
                s.received('s')
                with self.assertRaisesRegex(ValueError,'broken'): s.close()
            self.assertEqual(s.head[0],0)
            retry=a.Stream(root,[row],1)
            retry.schedule()
            retry.close()
            self.assertEqual(retry.head[0],1)

    def test_real_dispatch_crosses_tenth_while_first_sample_is_busy(self):
        from types import SimpleNamespace
        from tool_loop_runtime.concurrency import RequestLimiter, run_jobs
        from gpu_slots import use_gpu_slots
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(id=str(i), question='Q') for i in range(16)]
            crossed = threading.Event()
            def sample(row, folder, cfg):
                if row['id'] == '0':
                    self.assertTrue(crossed.wait(8), 'GPU queue stalled at first ten')
                if row['id'] == '10':
                    crossed.set()
                result = {'answer':'42'}
                a.transport.save_json(folder/'result.json',result)
                return result
            r=SimpleNamespace(run_sample=sample,run_jobs=run_jobs,recovery=SimpleNamespace(needs_run=lambda *a,**k: True))
            t=SimpleNamespace(RequestLimiter=RequestLimiter,ApiClient=object)
            with use_gpu_slots(r,t,list(range(4))), a.installed(r,10) as initialize:
                initialize(root,rows)
                def process(row):
                    result=r.run_sample(row,root/'samples'/row['id'],{'strategy_controller':{}})
                    return row,result,None,None
                r.run_jobs(rows,process,lambda _:None,t.RequestLimiter({}))
                self.assertFalse(r.recovery.needs_run(root/'samples/0'))
            with a.gzip.open(root/'controller_learning/stream/published.json.gz','rt') as f:
                self.assertEqual(a.json.load(f)[0],1)
