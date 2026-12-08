"""Deterministic, label-free manifests and immutable local-provider configuration."""
from collections import defaultdict, deque
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import random

BASE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare_manifest(args):
    root = Path(args.data_root).resolve()
    raw = (root / args.annotation).read_bytes()
    identity = dict(annotation_sha256=digest(raw), data_root=str(root), limit=args.limit, seed=args.seed,
                    ordering='task_round_robin_v2' if args.task_balanced else 'seeded_subset_round_robin_v1')
    folder = Path(args.output_root).resolve() / '_manifests' / args.run
    path = folder / 'evaluation.json'
    if path.exists():
        if read(folder / 'identity.json') != identity:
            raise ValueError('Run data/limit/seed changed; choose a new --run')
        if digest(path.read_bytes()) != read(folder / 'manifest_hash.json'):
            raise ValueError('Saved manifest changed')
        return path
    if args.report:
        raise ValueError('Cannot report a run that has no prepared manifest')
    rows = json.loads(raw)
    if len({r['item_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate annotation IDs')
    groups = defaultdict(list)
    for row in rows:
        groups[(row['task_type'], row['dataset_name'])].append(row)
    rng = random.Random(args.seed)
    queues = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        queues.append(deque(groups[key]))
    if args.task_balanced:
        families = defaultdict(list)
        for key, q in zip(sorted(groups), queues):
            families[key[0]].append(q)
        queues = []
        for subqueues in families.values():
            family = deque()
            while any(subqueues):
                for q in subqueues:
                    if q:
                        family.append(q.popleft())
            queues.append(family)
    selected = []
    while any(queues) and (not args.limit or len(selected) < args.limit):
        for q in queues:
            if q and (not args.limit or len(selected) < args.limit):
                selected.append(q.popleft())
    if args.limit and len(selected) != args.limit:
        raise ValueError('--limit exceeds dataset length')
    index = defaultdict(list)
    extensions = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
    for image in (root / 'images').rglob('*'):
        if image.is_file() and image.suffix.lower() in extensions:
            index[image.stem].append(image)
    hashes, prepared = {}, []
    for i, row in enumerate(selected):
        name = Path(str(row['image_id'])).name
        key = Path(name).stem if Path(name).suffix.lower() in extensions else name
        matches = index[key]
        image = matches[0] if len(matches) == 1 else root / 'images' / name
        prepared.append(dict(id=row['item_id'], image_id=str(row['image_id']), image=str(image),
                             image_lookup_error=None if len(matches) == 1 else f'{name}: expected one image, found {len(matches)}',
                             question=row['input'], task_type=row['task_type'], dataset_name=row['dataset_name']))
        if (i + 1) % 1000 == 0:
            print(f'Preparing shared manifest: {i+1}/{len(selected)}', flush=True)
    save(folder / 'identity.json', identity)
    save(path, prepared)
    save(folder / 'manifest_hash.json', digest(path.read_bytes()))
    return path


def audit_manifest(manifest):
    from PIL import Image
    errors, hashes = [], {}
    for row in read(manifest):
        try:
            if row.get('image_lookup_error'):
                raise ValueError(row['image_lookup_error'])
            path = Path(row['image'])
            if str(path) not in hashes:
                value = digest(path.read_bytes())
                with Image.open(path) as image:
                    image.load()
                hashes[str(path)] = value
            if row.get('image_sha256') and row['image_sha256'] != hashes[str(path)]:
                raise ValueError('Image checksum mismatch')
        except (OSError, ValueError) as exc:
            errors.append(dict(id=row['id'], error=str(exc)))
    target = manifest.parent / 'data_audit.json'
    save(target, dict(hashes=hashes, errors=errors))
    print(f'Audit: {len(errors)} sample errors; {target}')
    return int(bool(errors))


def config(args):
    arm = args['arm']
    cfg = read(BASE / 'frozen' / arm / 'experiment.json')
    cfg['max_tokens']['understand'] = args['understand_max_tokens']
    cfg['task_role_prompts'] = read(BASE / 'v24_task_prompts.json')
    cfg['tabflash_plan_format'] = args.get('plan_format', 'json_examples')
    cfg.pop('paired_supplement', None)
    cfg.pop('reasoning_effort', None)
    cfg.update(stream=False, timeout_seconds=7200, request_deadline_seconds=7200)
    cfg['transport_retries'] = 1
    for role in cfg['models']:
        cfg['models'][role] = 'TabFlash-4B'
        cfg['role_apis'][role] = dict(endpoint=f"http://127.0.0.1:{args[arm + '_port']}/v1/chat/completions",
                                     key_env='TABFLASH_LOCAL_UNUSED_KEY', require_key=False,
                                     request_options={}, model_revision='merged', output_limit_parameter='max_tokens')
    cfg['experiment'].update(profile='TabFlash-4B', nominal_size_b=4, model_revision='merged',
                             image_policy='Per-image official dynamic patches; multiple images concatenate in one visual slot in input order, globally pruned.')
    cfg['workflow_revision'] = dict(version=arm, scope='Frozen workflow; all roles TabFlash; empty independent memory; batch learning 10')
    source, model = Path(args['source_path']).resolve(), Path(args['model_path']).resolve()
    if not (source / 'inference.py').is_file() or not (model / 'config.json').is_file():
        raise ValueError('Missing TabFlash source inference.py or checkpoint config.json')
    cfg['local_provider'] = dict(model_path=str(model), source_path=str(source), seed=args['seed'],
                                max_dynamic_patch=12, drop_rate=0.3, drop_method='bottomk',
                                q_cond_off=False, prune_norm_layer_idx=-1,
                                multi_image='ordered_patch_concat_global_pruning_v1',
                                tools='schema_to_json_action_v1',
                                model_config_sha256=digest((model / 'config.json').read_bytes()),
                                adapter_sha256={p.name: digest(p.read_bytes()) for p in BASE.glob('*.py')},
                                source_sha256={str(p.relative_to(source)): digest(p.read_bytes()) for p in
                                               [source / 'inference.py'] + sorted((source / 'internvl').rglob('*.py'))},
                                checkpoint_files={str(p.relative_to(model)): [p.stat().st_size, p.stat().st_mtime_ns]
                                                  for p in sorted(model.rglob('*')) if p.is_file() and '.cache' not in p.parts})
    packages = {}
    for name in ('torch', 'torchvision', 'transformers', 'tokenizers', 'flash-attn', 'peft', 'timm', 'accelerate', 'Pillow'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cfg['local_provider']['packages'] = packages
    return cfg
