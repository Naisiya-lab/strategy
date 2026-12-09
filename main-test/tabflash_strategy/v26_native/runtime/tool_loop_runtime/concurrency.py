"""Legacy comLLM adaptive policy, shared by all wire attempts in one process."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import signal
import threading
import time


class DispatchStopped(Exception):
    """No request sent; completed stages remain resumable."""


class AdaptiveConcurrency:
    # Ported from D:/PS/comLLM/pctr_glm.py. Only the initial value changes.
    def __init__(self, maximum=20, initial=20, cooldown=30, recovery=60, now=None):
        if type(maximum) is not int or type(initial) is not int or not 1 <= initial <= maximum:
            raise ValueError('Require 1 <= initial concurrency <= maximum')
        if cooldown < 0 or recovery < 0:
            raise ValueError('Concurrency intervals must be nonnegative')
        self.maximum, self.current = maximum, initial
        self.cooldown, self.recovery = cooldown, recovery
        self.until = 0.0
        self.changed = time.monotonic() if now is None else now
        self.last_drop = float('-inf')
        self.events = deque(maxlen=20)
        self.successes = self.consecutive = 0

    def observe(self, success, code=None, now=None):
        now = time.monotonic() if now is None else now
        self.events.append(success)
        self.successes += int(success)
        self.consecutive = 0 if success else self.consecutive + 1
        errors = len(self.events) - sum(self.events)
        unhealthy = self.consecutive >= 3 or (len(self.events) >= 10 and errors / len(self.events) >= .3)
        if not success and (code == 429 or unhealthy) and now - self.last_drop >= self.cooldown:
            self.current = max(1, self.current // 2)
            self.until = now + self.cooldown
            self.last_drop = self.changed = now
            self.events.clear()
            self.successes = self.consecutive = 0
            return 'reduced'
        if (success and self.current < self.maximum and now >= self.until
                and now - self.changed >= self.recovery and self.successes >= 20
                and len(self.events) == 20 and errors <= 2):
            self.current += 1
            self.changed = now
            self.successes = 0
            return 'increased'
        return None


class RequestLimiter:
    def __init__(self, cfg, changed=None):
        options = cfg.get('concurrency', {})
        self.enabled = options.get('enabled', False)
        self.controller = AdaptiveConcurrency(
            maximum=options.get('maximum', 20) if self.enabled else 1,
            initial=options.get('initial', 20) if self.enabled else 1,
            cooldown=options.get('cooldown_seconds', 30),
            recovery=options.get('recovery_seconds', 60))
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.active = 0
        self.failed_attempts = 0
        self.changed = changed

    def stop(self):
        with self.condition:
            self.stopped.set()
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            ctl = self.controller
            return {'active': self.active, 'limit': ctl.current, 'maximum': ctl.maximum,
                    'cooling_seconds': round(max(0, ctl.until-time.monotonic()), 1),
                    'stopped': self.stopped.is_set()}

    @contextmanager
    def slot(self):
        with self.condition:
            while True:
                if self.stopped.is_set():
                    raise DispatchStopped('Scheduling stopped before sending request')
                if self.active < self.controller.current and time.monotonic() >= self.controller.until:
                    self.active += 1
                    break
                self.condition.wait(timeout=.25)
        try:
            yield
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()

    def observe(self, success, code=None):
        if not self.enabled:
            return
        with self.condition:
            self.failed_attempts = 0 if success else self.failed_attempts + 1
            adjustment = self.controller.observe(success, code)
            if adjustment and self.changed:
                self.changed({'adjustment': adjustment, 'http_status': code, **self.snapshot()})
            self.condition.notify_all()
            if self.failed_attempts >= 50:
                self.stop()
                return 'outage'


def run_jobs(items, work, completed, limiter, progress=None, *, keep_limiter=False):
    """Bounded sample pool; only coordinator aggregates results and reports.

    SIGINT stops admission, drains in-flight responses, and retains the run lock
    until every worker exits. A sample never has concurrent stage calls.
    """
    pool = ThreadPoolExecutor(max_workers=limiter.controller.maximum)
    pending = iter(items)
    futures = set()
    interrupted = False
    failure = None
    old_handler = None

    def interrupt(*_):
        nonlocal interrupted
        interrupted = True
        limiter.stop()

    if threading.current_thread() is threading.main_thread():
        old_handler = signal.signal(signal.SIGINT, interrupt)
    try:
        exhausted = False
        while futures or (not exhausted and not limiter.stopped.is_set()):
            while not exhausted and not limiter.stopped.is_set() and len(futures) < limiter.controller.maximum:
                item = next(pending, None)
                if item is None:
                    exhausted = True
                    break
                futures.add(pool.submit(work, item))
            done, _ = wait(futures, timeout=.25, return_when=FIRST_COMPLETED)
            for future in done:
                futures.remove(future)
                try:
                    completed(future.result())
                except DispatchStopped:
                    pass
                except BaseException as exc:
                    failure = failure or exc
                    limiter.stop()
            if progress:
                state = limiter.snapshot()
                progress.concurrency = f"{state['active']}/{state['limit']} max={state['maximum']} cooling={state['cooling_seconds']}s" + (' draining' if state['stopped'] else '')
                progress.show()
    finally:
        if not keep_limiter or interrupted or failure:
            limiter.stop()
        pool.shutdown(wait=True, cancel_futures=True)
        if old_handler is not None:
            signal.signal(signal.SIGINT, old_handler)
    if interrupted:
        raise KeyboardInterrupt
    if failure:
        raise failure
