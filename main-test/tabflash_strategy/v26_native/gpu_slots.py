"""Local dispatch only. A sample owns one GPU slot until its workflow returns."""
import queue
import threading
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def use_gpu_slots(runner, transport, gpus):
    free = queue.Queue()
    for index in range(len(gpus)):
        free.put(index)
    local = threading.local()
    original_jobs = runner.run_jobs
    original_client = transport.ApiClient
    original_limiter = transport.RequestLimiter

    class LocalLimiter(original_limiter):
        def __init__(self, cfg, changed=None):
            super().__init__(dict(cfg, concurrency=dict(enabled=True, initial=len(gpus),
                                                       maximum=len(gpus))), changed)
            # Keep stop/drain semantics; do not apply API quota backoff to local slots.
            self.enabled = False

    class LocalClient(original_client):
        def call(self, body, sid, stage):
            # Maintenance outside the sample pool runs at the batch barrier.
            return super().call(dict(body, _tabflash_slot=getattr(local, 'slot', 0)), sid, stage)

    def jobs(items, work, completed, limiter, *args, **kwargs):
        def on_gpu(item):
            local.slot = free.get()
            try:
                return work(item)
            finally:
                free.put(local.slot)
                del local.slot
        return original_jobs(items, on_gpu, completed, limiter, *args, **kwargs)

    with patch.object(runner,'run_jobs',jobs), patch.object(transport,'ApiClient',LocalClient), patch.object(transport,'RequestLimiter',LocalLimiter):
        yield


class Router:
    def __init__(self, pools):
        self.pools = pools

    def call(self, body):
        request = dict(body)
        slot = request.pop('_tabflash_slot')
        if type(slot) is not int or not 0 <= slot < len(self.pools):
            raise ValueError('Invalid local GPU slot')
        return self.pools[slot].call(request)
