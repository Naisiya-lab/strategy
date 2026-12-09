"""Bind a fixed validation library with the same coarse scope filtering as online use."""
from copy import deepcopy
from pathlib import Path
from .domains import domain_of
from .storage import digest,immutable_json


def bind_frozen_domain(cfg,row,folder):
    options=cfg.get('strategy',{})
    if not options.get('enabled') or not options.get('domain_filter'):return cfg
    if options.get('mode')!='validation':raise ValueError('Fixed domain filtering is for validation snapshots')
    bundle=options['bundle'];domain=domain_of(row)
    versions=sorted(v for v,e in bundle['entries'].items() if not e.get('scopes') or domain in e['scopes'] or 'shared' in e['scopes'])
    snapshot=dict(bundle['snapshot'],versions=versions,domain=domain,source_snapshot=bundle['snapshot_id'])
    sid=digest(snapshot)
    immutable_json(Path(options['library'])/'snapshots'/(sid+'.json'),snapshot)
    immutable_json(Path(folder)/'strategy_binding.json',{'snapshot':sid,'source_snapshot':bundle['snapshot_id'],
                   'domain':domain,'versions':versions,'purpose':'fixed_validation'})
    live=deepcopy(cfg)
    live['strategy'].update(snapshot_id=sid,bundle={'snapshot_id':sid,'snapshot':snapshot,
                            'entries':{v:bundle['entries'][v] for v in versions}})
    return live
