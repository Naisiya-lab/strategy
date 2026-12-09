import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import unittest

from gpu_slots import Router, use_gpu_slots
sys.path.insert(0,str(Path(__file__).resolve().parent/'runtime'))
from tool_loop_runtime.concurrency import RequestLimiter, run_jobs

class TestSlots(unittest.TestCase):
    def test_sample_affinity_and_limit(self):
        for n in (1,2,4):
            lock=threading.Lock()
            active=set()
            owners={}
            barrier=threading.Barrier(n)
            class Target:
                def __init__(self,k): self.k=k
                def call(self,b):
                    assert '_tabflash_slot' not in b
                    return self.k
            router=Router([Target(k) for k in range(n)])
            class Base:
                def call(self,b,sid,stage): return router.call(b)
            runner=SimpleNamespace(run_jobs=run_jobs)
            transport=SimpleNamespace(RequestLimiter=RequestLimiter,ApiClient=Base)
            with use_gpu_slots(runner,transport,list(range(n))):
                limit=transport.RequestLimiter({'concurrency':{'enabled':True,'maximum':10,'initial':10}})
                self.assertEqual((limit.controller.current,limit.controller.maximum),(n,n))
                def work(i):
                    client=transport.ApiClient();k=client.call({},i,'strategy')
                    with lock:
                        self.assertNotIn(k,active);active.add(k)
                    if i<n:barrier.wait(timeout=10)
                    for stage in ('understand','select','solve','check'):
                        self.assertEqual(client.call({},i,stage),k)
                    with lock: active.remove(k)
                    owners[i]=k
                runner.run_jobs(list(range(10)),work,lambda _:None,limit)
            self.assertEqual(len(owners),10)
            self.assertEqual(len(set(owners.values())),n)

if __name__=='__main__':unittest.main()
