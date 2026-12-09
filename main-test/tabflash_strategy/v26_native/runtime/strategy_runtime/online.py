"""Task-completion driven maintenance. One writer under the runner's run lock.

Maintenance is drained in the completion callback before more jobs are scheduled;
already running tasks retain their bindings. No sample-count trigger or gold input.
"""
from copy import deepcopy
from pathlib import Path
import threading
import os
import json
from .storage import read, digest, immutable_json
from .library import StrategyLibrary, freeze_config
from .maintenance import run_batch
from .online_publication import record_pending, validated_snapshot, excluded_versions, execution_snapshot


class OnlineStrategies:
    def __init__(self, root, cfg, client, maintain=run_batch):
        self.root=Path(root); self.cfg=deepcopy(cfg); self.client=client; self.maintain=maintain
        self.folder=self.root/'online'; self.folder.mkdir(exist_ok=True)
        self.library=StrategyLibrary(self.folder/'library')
        self.mutex=threading.RLock()
        self.path=self.folder/'state.json'
        self.state=read(self.path) if self.path.exists() else {'schema':'online_strategy_v1','snapshot':None,'events':[]}
        self._save()

    def _save(self):
        temporary=self.path.with_suffix('.tmp')
        with temporary.open('w',encoding='utf-8') as f:
            json.dump(self.state,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temporary,self.path)

    def bind(self, folder, cfg):
        """Freeze before the first model request; resume reuses exactly that binding."""
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        with self.mutex:
            path=folder/'strategy_binding.json'
            binding=read(path) if path.exists() else {'snapshot':execution_snapshot(self.library,validated_snapshot(self.library,cfg=self.cfg) or self.state['snapshot'])}
            immutable_json(path,binding)
            live=deepcopy(cfg);snapshot=binding['snapshot']
            live['strategy']={'enabled':False}
            if snapshot:
                live['strategy']={'enabled':True,'library':str(self.library.root.resolve()),
                    'snapshot_id':snapshot,'mode':'online','max_items':3,'max_utf8_bytes':4096}
                freeze_config(live)
            return live

    def enqueue(self, folder):
        folder=Path(folder).resolve()
        result=folder/'result.json'
        error=folder/'error.json'
        if not result.exists():
            # Record incomplete execution without inventing final-answer evidence.
            if error.exists():
                value=read(error);key=digest({'sample':str(folder),'error':value})
                with self.mutex:
                    if not any(e['id']==key for e in self.state['events']):
                        self.state['events'].append({'id':key,'sample':str(folder),'status':'incomplete',
                            'reason':'No final result; retry execution before evidence maintenance','error':value})
                        self._save()
            return
        value=read(result);key=digest({'id':value['id'],'result':digest(value)})
        with self.mutex:
            if any(e['id']==key for e in self.state['events']):return
            self.state['events'].append({'id':key,'sample':str(folder),'result_hash':digest(value),'status':'pending'})
            self._save()

    def recover(self, rows):
        # Backfill a crash between final-result persistence and completion notification.
        for row in rows:self.enqueue(self.root/'samples'/row['id'])

    def drain(self):
        for event in self.state['events']:
            if event['status'] not in ('pending','working'):continue
            with self.mutex:
                if event['status']=='pending':
                    event.update(status='working',base_snapshot=self.state['snapshot'],base_candidate_snapshot=self.state.get('candidate_snapshot') or self.state['snapshot'])
                    self._save()
            folder=self.folder/'operations'/event['id']
            try:
                if digest(read(Path(event['sample'])/'result.json'))!=event['result_hash']:
                    raise ValueError('Queued evidence changed before maintenance')
                outcome=self.maintain(self.library,None,folder,self.cfg,[event['sample']],None,
                    event.get('base_candidate_snapshot',event['base_snapshot']),client=self.client,max_cases=1)
                candidate_snapshot=outcome.get('candidate_snapshot')
                pending=record_pending(self.library,candidate_snapshot,event['id'])
                snapshot=validated_snapshot(self.library,cfg=self.cfg)
                with self.mutex:
                    if candidate_snapshot:self.state['candidate_snapshot']=candidate_snapshot
                    if snapshot:self.state['snapshot']=snapshot
                    event.update(status='done',outcome=outcome,adopted_snapshot=snapshot,
                                 publication_status='awaiting_validation' if pending else 'no_candidate_update')
                    self._save()
                print('Strategy maintenance: '+outcome['status']+' | '+Path(event['sample']).name+' | publication: '+event.get('publication_status','unchanged'),flush=True)
            except Exception as exc:
                with self.mutex:
                    event.update(status='failed',error=type(exc).__name__+': '+str(exc));self._save()
                print('Strategy maintenance retained previous version: '+str(exc),flush=True)
