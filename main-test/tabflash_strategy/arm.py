"""One coordinator owns all sample writes and batch learning for an experiment arm."""
import json
import os
from pathlib import Path
import signal
import sys

BASE = Path(__file__).resolve().parent


def main(args):
    arm = args['arm']
    sys.path.insert(0, str(BASE / 'frozen' / arm))
    os.environ['AGENT_CIRCLE_RUNS'] = str(Path(args['output_root']).resolve() / arm)
    from experiment import config, read
    from tool_loop_runtime import runner, transport
    original_progress = transport.RunProgress
    class ArmProgress(original_progress):
        def __init__(self, *values):
            super().__init__(*values)
            if self.bar is not None:
                self.bar.set_description(arm)
                self.bar.pos = -(1 if args['version'] == 'both' and arm == 'v22' else 0)
    transport.RunProgress = ArmProgress
    cfg = config(args)
    source = Path(args['manifest'])
    count = len(read(source))
    if args['report']:
        root = runner.run_root(args['run'])
        lock = runner.acquire_lock(root)
        try:
            runner.report(root)
        finally:
            lock.unlink(missing_ok=True)
        print(f'{arm} audit report: {root / "review.html"}', flush=True)
        return 0
    prepared = runner.prepare(cfg, args['run'], source, count)
    root = prepared[0]
    print(f'{arm}: {count} samples; results={root}; empty initial memory; batch learning=10', flush=True)
    if args['check_only']:
        return 0
    from gateway import Pool, serve
    pool, server = None, None
    def stop(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        pool = Pool(args[arm + '_gpus'], cfg['local_provider'], Path(args['output_root']) / '_logs' / args['run'] / arm)
        server = serve(pool, args[arm + '_port'])
        # Exactly one runner, regardless of the GPU count. It retains original
        # per-stage recovery and deterministic batch commits from the frozen arm.
        return runner.run(cfg, args['run'], source, count, prepared=prepared)
    finally:
        if pool:
            pool.close()
        if server:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    raise SystemExit(main(json.loads(sys.argv[1])))
