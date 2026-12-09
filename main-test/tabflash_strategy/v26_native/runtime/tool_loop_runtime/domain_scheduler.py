"""One task/maintenance phase per domain, concurrent across independent domains."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import signal
import threading
import time
from .concurrency import DispatchStopped
from strategy_runtime.domains import domain_of


def run_domain_jobs(items, work, completed, maintain, limiter, progress=None, *, recovery_domains=(), record=None):
    queues=defaultdict(deque)
    admitted=time.monotonic();ready={};timings={}
    for item in items:queues[domain_of(item)].append(item)
    for domain in recovery_domains:queues[domain]
    pool=ThreadPoolExecutor(max_workers=limiter.controller.maximum)
    futures={};interrupted=False;failure=None;old_handler=None;states={};cycles=[];maintenance_done=0
    def interrupt(*_):
        nonlocal interrupted
        interrupted=True;limiter.stop()
    def measured(fn,arg):
        begin=time.monotonic();result=fn(arg)
        return result,begin,time.monotonic()
    def submit(domain,phase,item=None):
        states[domain]=phase
        arg=domain if phase=='maintenance' else item
        future=pool.submit(measured,maintain if phase=='maintenance' else work,arg)
        futures[future]=(domain,phase,item,time.monotonic())
    if threading.current_thread() is threading.main_thread():old_handler=signal.signal(signal.SIGINT,interrupt)
    try:
        # Recovery runs inside its own lane too; a slow domain does not block others.
        for domain in queues:submit(domain,'maintenance')
        while futures:
            done,_=wait(futures,timeout=.25,return_when=FIRST_COMPLETED)
            for future in done:
                domain,phase,item,submitted=futures.pop(future)
                try:
                    outcome,begin,end=future.result()
                    if phase=='execute':
                        timings[item['id']]={'domain':domain,'queue_wait_seconds':begin-admitted,
                                             'executor_wait_seconds':begin-submitted,'execution_seconds':end-begin}
                        if record:record(item,dict(timings[item['id']],maintenance_seconds=None))
                        completed(outcome)  # answers progress before maintenance starts
                        ready[domain]=item
                        if not limiter.stopped.is_set():submit(domain,'maintenance')
                    else:
                        prior=ready.pop(domain,None)
                        if prior is not None:
                            metrics=timings.pop(prior['id']);metrics['maintenance_seconds']=end-begin
                            cycles.append(metrics['execution_seconds']+metrics['maintenance_seconds']);maintenance_done+=1
                            if record:record(prior,metrics)
                        if queues[domain] and not limiter.stopped.is_set():submit(domain,'execute',queues[domain].popleft())
                        else:states[domain]='done'
                except DispatchStopped:states[domain]='stopped'
                except BaseException as exc:
                    failure=failure or exc;limiter.stop();states[domain]='failed'
            if progress:
                state=limiter.snapshot()
                remaining=sum(len(q) for q in queues.values())+len(futures)
                eta='warming_up'
                if cycles:
                    mean=sum(cycles)/len(cycles)
                    lane=max((len(queues[d])+(states[d] not in ('done','stopped','failed')) for d in queues),default=0)
                    eta=str(round(max(lane,remaining/limiter.controller.maximum)*mean))+'s'
                progress.concurrency=(f"{state['active']}/{state['limit']} max={state['maximum']} " +
                                      f"maintenance={maintenance_done} cycle_ETA~{eta} " + ' '.join(d+':'+s for d,s in states.items()))
                progress.show()
    finally:
        limiter.stop();pool.shutdown(wait=True,cancel_futures=True)
        if old_handler is not None:signal.signal(signal.SIGINT,old_handler)
    if interrupted:raise KeyboardInterrupt
    if failure:raise failure
