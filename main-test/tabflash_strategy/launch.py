"""Two independent strategy experiments, each with one shared learning coordinator."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

BASE = Path(__file__).resolve().parent
REMOTE = '/nc1test1/lwj/strategy/main-test/tabflash'


def gpu_list(value):
    parts = value.split(',')
    if not parts or any(not re.fullmatch(r'\d+', p) for p in parts):
        raise argparse.ArgumentTypeError('Use comma-separated GPU indices, e.g. 0,1')
    parts = [str(int(p)) for p in parts]
    if len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError('Duplicate GPU indices')
    return parts


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', choices=['both', 'v20', 'v22'], default='both')
    p.add_argument('--v20-gpus', type=gpu_list, default=gpu_list('0,1'))
    p.add_argument('--v22-gpus', type=gpu_list, default=gpu_list('2,3'))
    p.add_argument('--gpus', type=gpu_list, help='GPU list for a single --version')
    p.add_argument('--run', default='smoke20', help='Immutable experiment name; same name resumes')
    p.add_argument('--limit', type=int, default=20, help='Samples; 0 means all')
    p.add_argument('--plan-format', choices=('json_examples','tagged','json'), default='json_examples')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data-root', default='/nc1test1/lwj/data/MMTab_eval')
    p.add_argument('--annotation', default='MMTab-eval_test_data_49K.json')
    p.add_argument('--model-path', default=REMOTE + '/weights/both_lora_qcond_progressive_1_kl_2e-4_continue_1epoch_4b_merged')
    p.add_argument('--source-path', default=REMOTE + '/code/InternVL/internvl_chat')
    p.add_argument('--output-root', default=str(BASE / 'runs'))
    p.add_argument('--v20-port', type=int, default=18720)
    p.add_argument('--v22-port', type=int, default=18722)
    p.add_argument('--understand-max-tokens', type=int, default=8192)
    p.add_argument('--audit-data', action='store_true', help='Hash and decode selected images once without loading a model')
    p.add_argument('--task-balanced', action='store_true', help='Interleave task families before subsets for coverage testing')
    p.add_argument('--check-only', action='store_true', help='Prepare/freeze data and configuration, no CUDA imports')
    p.add_argument('--report', action='store_true', help='Generate framework audit reports without model loading')
    return p


def validate(args):
    arms = ['v20', 'v22'] if args.version == 'both' else [args.version]
    if args.gpus:
        if len(arms) != 1:
            raise ValueError('--gpus requires --version v20 or v22')
        setattr(args, arms[0] + '_gpus', args.gpus)
    if len(arms) == 2 and set(args.v20_gpus) & set(args.v22_gpus):
        raise ValueError('v20 and v22 GPU lists must not overlap')
    if args.limit < 0 or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run):
        raise ValueError('Invalid run name or limit')
    if len(arms) == 2 and args.v20_port == args.v22_port:
        raise ValueError('Each version needs a different local port')
    return arms


def main():
    args = parser().parse_args()
    arms = validate(args)
    if args.understand_max_tokens < 1:
        raise ValueError('Positive understanding budget required')
    from experiment import prepare_manifest, audit_manifest
    manifest = prepare_manifest(args)
    if args.audit_data:
        return audit_manifest(manifest)
    children = []
    try:
        for arm in arms:
            gpus = getattr(args, arm + '_gpus')
            print(f'{arm}: {len(gpus)} single-GPU workers on {",".join(gpus)}; shared learning batch=10', flush=True)
            payload = dict(vars(args), arm=arm, manifest=str(manifest))
            children.append(subprocess.Popen([sys.executable, '-u', str(BASE / 'arm.py'), json.dumps(payload)],
                                             env=dict(os.environ, PYTHONUNBUFFERED='1')))
        return int(any([child.wait() != 0 for child in children]))
    finally:
        # SIGTERM is handled in arm.py, which closes its model workers as well.
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait()


if __name__ == '__main__':
    raise SystemExit(main())
