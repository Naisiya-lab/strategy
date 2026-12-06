"""Domain-local maintenance. Event receipts are authoritative; index is rebuildable."""
from copy import deepcopy
from pathlib import Path
from contextlib import closing
import sqlite3
import threading
import time
import re
from .storage import read, digest, immutable_json, atomic_json
from .library import StrategyLibrary, freeze_config
from .maintenance import run_batch
from .online_publication import record_pending, validated_snapshot, excluded_versions, execution_snapshot
from .domains import DOMAINS, MAPPING_VERSION, domain_metadata


class DomainOnlineStrategies:
    def __init__(self, root, cfg, client, maintain=run_batch):
        self.root=Path(root);self.cfg=deepcopy(cfg);self.client=client;self.maintain=maintain
        self.folder=self.root/'online';self.folder.mkdir(exist_ok=True)
        self.library=StrategyLibrary(self.folder/'library');self.path=self.folder/'state.json'
        self.index=self.folder/'history.sqlite';self.mutex=threading.RLock()
        self.locks={d:threading.Lock() for d in DOMAINS}
        self.rows={r['id']:r for r in read(self.root/'selected.json')}
        self.state=read(self.path) if self.path.exists() else {
            'schema':'online_domains_v2','mapping_version':MAPPING_VERSION,'shared_snapshot':None,
            'domains':{d:{'snapshot':None,'consumed':0} for d in DOMAINS}}
        if self.state.get('schema')!='online_domains_v2' or self.state.get('mapping_version')!=MAPPING_VERSION:
            raise ValueError('Domain scheduling needs a new run; old online state is not migrated implicitly')
        seed=cfg.get('strategy',{}).get('bundle')
        if seed and not self.path.exists():
            if seed['snapshot']['purpose'] not in ('engineering','production'):
                raise ValueError('Shared seed requires engineering review or a validated release')
            from .storage import Objects
            source=StrategyLibrary(cfg['strategy']['library'])
            for v,e in seed['entries'].items():
                if 'support_ref' in e:Objects(self.library.root/'support').put(source.support(v))
                self.library.put(e)
            shared=dict(seed['snapshot'],purpose='online',frozen_shared=True)
            if seed['snapshot']['purpose']=='production':shared['validated_release']=seed['snapshot_id']
            sid=digest(shared);immutable_json(self.library.root/'snapshots'/(sid+'.json'),shared)
            self.state['shared_snapshot']=sid
        self.rebuild_index();self._save()

    def _save(self):atomic_json(self.path,self.state)

    def _index_event(self, db, e):
        db.execute('INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?,?)',
                   (e['id'],e['domain'],e['sequence'],e['status'],e['sample'],e.get('category','incomplete'),e.get('question','')))
        if e.get('followup_required'):
            db.execute('INSERT OR REPLACE INTO followup_candidates VALUES (?,?,?,?)',
                       (e['id'],e['domain'],e['sequence'],e['sample']))
        else:
            db.execute('DELETE FROM followup_candidates WHERE id=?',(e['id'],))
        for item in e.get('history',[]):
            if item.get('reason')=='unresolved_maintenance_followup':
                db.execute('INSERT OR IGNORE INTO followup_links VALUES (?,?)',(item['event_id'],e['id']))

    def rebuild_index(self):
        with closing(sqlite3.connect(self.index)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, domain TEXT, sequence INTEGER, status TEXT, sample TEXT, category TEXT, question TEXT)')
            db.execute('CREATE INDEX IF NOT EXISTS domain_events ON events(domain,status,sequence)')
            db.execute('CREATE TABLE IF NOT EXISTS followup_candidates (id TEXT PRIMARY KEY, domain TEXT, sequence INTEGER, sample TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS followup_links (source_id TEXT PRIMARY KEY, consumer_id TEXT)')
            db.execute('DELETE FROM followup_candidates');db.execute('DELETE FROM followup_links')
            db.execute('DELETE FROM events');latest={}
            for path in (self.folder/'events').glob('*.json'):
                e=read(path);self._index_event(db,e)
                if e['status'] in ('done','failed') and e['sequence']>latest.get(e['domain'],{}).get('sequence',0):latest[e['domain']]=e
            for domain,e in latest.items():
                self.state['domains'][domain]={'snapshot':e.get('result_snapshot'),'candidate_snapshot':e.get('candidate_result_snapshot',e.get('base_candidate_snapshot')),'consumed':e['sequence']}

    def _event(self,e):
        atomic_json(self.folder/'events'/(e['id']+'.json'),e)
        with closing(sqlite3.connect(self.index)) as db, db:self._index_event(db,e)

    def events(self, domain=None, statuses=None):
        clauses=[];args=[]
        if domain:clauses.append('domain=?');args.append(domain)
        if statuses:
            clauses.append('status IN ('+','.join('?' for _ in statuses)+')');args.extend(statuses)
        with closing(sqlite3.connect(self.index)) as db:
            ids=[r[0] for r in db.execute('SELECT id FROM events'+(' WHERE '+' AND '.join(clauses) if clauses else '')+' ORDER BY sequence,id',args)]
        return [read(self.folder/'events'/(eid+'.json')) for eid in ids]

    def bind(self,folder,cfg,row=None):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        with self.mutex:
            path=folder/'strategy_binding.json'
            if path.exists():binding=read(path)
            else:
                meta=domain_metadata(row or self.rows.get(folder.name,{}));domain=meta['domain']
                experimental=self.cfg.get('online_strategy',{}).get('experimental_candidate_reuse',False)
                if experimental:
                    # Isolated online evaluation: never write a production release.
                    local=self.state['domains'][domain].get('candidate_snapshot')
                    shared=None
                else:
                    local=execution_snapshot(self.library,validated_snapshot(self.library,domain,self.cfg) or self.state['domains'][domain]['snapshot']);shared=execution_snapshot(self.library,self.state['shared_snapshot'])
                excluded=excluded_versions(self.library)
                versions={};sources={}
                for sid in (shared,local):
                    if sid:
                        for v,e in self.library.bundle(sid)['entries'].items():
                            if v in excluded:continue
                            if e.get('scopes') and domain not in e['scopes'] and 'shared' not in e['scopes']:
                                continue
                            if e['strategy_id'] not in versions:
                                versions[e['strategy_id']]=v;sources[v]=sid
                snapshot=None
                if versions:
                    value={'schema':'strategy_snapshot_v1','purpose':'validation' if experimental else 'online','versions':sorted(versions.values()),
                           'domain_snapshot':local,'shared_snapshot':shared}
                    snapshot=digest(value);immutable_json(self.library.root/'snapshots'/(snapshot+'.json'),value)
                binding={'snapshot':snapshot,'domain_metadata':meta,'domain_snapshot':local,
                         'shared_snapshot':shared,'version_sources':sources,
                         'experimental_candidate_reuse':experimental}
                immutable_json(path,binding)
            live=deepcopy(cfg);live['strategy']={'enabled':False}
            if binding['snapshot']:
                live['strategy']={'enabled':True,'library':str(self.library.root.resolve()),
                    'snapshot_id':binding['snapshot'],'mode':'validation' if binding.get('experimental_candidate_reuse') else 'online','max_items':3,'max_utf8_bytes':4096}
                freeze_config(live)
            return live

    def enqueue(self,folder):
        folder=Path(folder).resolve();result=folder/'result.json';error=folder/'error.json'
        if not result.exists() and not error.exists():return
        value=read(result if result.exists() else error)
        key=digest({'sample':str(folder),'result' if result.exists() else 'error':digest(value)})
        with self.mutex:
            if (self.folder/'events'/(key+'.json')).exists():return
            binding=read(folder/'strategy_binding.json') if (folder/'strategy_binding.json').exists() else {}
            meta=binding.get('domain_metadata',domain_metadata(self.rows.get(folder.name,{})));domain=meta['domain']
            with closing(sqlite3.connect(self.index)) as db:
                seq=db.execute('SELECT COALESCE(MAX(sequence),0)+1 FROM events WHERE domain=?',(domain,)).fetchone()[0]
            category=('failed' if value.get('execution_status') in ('communication_failed','budget_exhausted','rework_failed') or not value.get('answer','').strip()
                      else 'fallback' if value.get('execution_status')=='model_fallback'
                      else 'reworked' if value.get('rework_used') else 'completed')
            from .stage_facts import stage_facts
            feedback={}
            if result.exists() and (folder/'evidence/events').is_dir():
                from .experience_feedback import collect_feedback
                from .trace_reader import TraceReader
                feedback=collect_feedback(TraceReader(folder))
            self._event({'observed_signals':stage_facts(value),'id':key,'domain':domain,'domain_metadata':meta,'sequence':seq,'sample':str(folder),
                         'injected_versions':feedback.get('injected_versions',{}),
                         'result_hash':digest(value),'status':'pending' if result.exists() else 'incomplete',
                         'category':category,'question':self.rows.get(folder.name,{}).get('question','')})

    def recover(self,rows):
        for row in rows:self.enqueue(self.root/'samples'/row['id'])

    def _history(self,event):
        # Select at most one related past case per observed execution category.
        terms=list(dict.fromkeys(re.findall(r'\w+',event['question'].lower())))[:24]
        score=' + '.join('CASE WHEN lower(question) LIKE ? THEN 1 ELSE 0 END' for _ in terms) or '0'
        selected=[]
        with closing(sqlite3.connect(self.index)) as db:
            # A later real task offers one bounded opportunity to revisit an
            # incomplete review. No extra maintenance call, and never a retry loop.
            followup=db.execute('SELECT f.sample,f.id FROM followup_candidates f LEFT JOIN followup_links l ON f.id=l.source_id WHERE f.domain=? AND f.sequence<? AND f.sample<>? AND l.source_id IS NULL ORDER BY f.sequence,f.id LIMIT 1',
                                (event['domain'],event['sequence'],event['sample'])).fetchone()
            if followup:
                prior=read(self.folder/'events'/(followup[1]+'.json'))
                selected.append({'sample':followup[0],'event_id':followup[1],
                    'reason':'unresolved_maintenance_followup',
                    'previous_status':prior.get('outcome',{}).get('status',prior['status']),
                    'unresolved_read_count':prior.get('outcome',{}).get('unresolved_read_count')})
            for category in ('failed','reworked','fallback','completed'):
                rows=db.execute("SELECT sample,id FROM events WHERE domain=? AND sequence<? AND sample<>? AND status IN ('done','failed') AND category=? ORDER BY ("+score+") DESC, sequence DESC LIMIT 16",
                               [event['domain'],event['sequence'],event['sample'],category]+['%'+t+'%' for t in terms]).fetchall()
                signals=set(event.get('observed_signals',[]))
                def relevance(row):
                    prior=read(self.folder/'events'/(row[1]+'.json'))
                    return (len(set(event.get('injected_versions',{})).intersection(prior.get('injected_versions',{}))),
                            len(signals.intersection(prior.get('observed_signals',[]))))
                rows=[r for r in rows if r[0] not in {h['sample'] for h in selected}]
                row=max(rows,key=relevance) if rows else None
                if row:selected.append({'sample':row[0],'event_id':row[1]})
        return selected[:4]

    def drain(self,domain=None):
        if domain is None:
            for d in DOMAINS:self.drain(d)
            return
        with self.locks[domain]:
            for e in self.events(domain,('pending','working')):
                with self.mutex:
                    if e['status']=='pending':
                        e.update(status='working',base_snapshot=self.state['domains'][domain]['snapshot'],
                            base_candidate_snapshot=self.state['domains'][domain].get('candidate_snapshot') or self.state['domains'][domain]['snapshot'],history=self._history(e))
                        self._event(e)
                started=time.monotonic();folder=self.folder/'operations'/e['id']
                try:
                    if digest(read(Path(e['sample'])/'result.json'))!=e['result_hash']:raise ValueError('Queued evidence changed')
                    cfg=deepcopy(self.cfg)
                    cfg['online_strategy']=dict(cfg.get('online_strategy',{}),domain=domain,
                        current_sample=Path(e['sample']).name,history_watermark=e['sequence']-1,
                        followup_cases=[dict(h,case_id=Path(h['sample']).name) for h in e['history'] if h.get('reason')=='unresolved_maintenance_followup'],
                        shared_snapshot=self.state['shared_snapshot'])
                    samples=[e['sample']]+[h['sample'] for h in e['history']]
                    scoped=self.client.scoped(folder) if hasattr(self.client,'scoped') else self.client
                    outcome=self.maintain(self.library,None,folder,cfg,samples,None,e.get('base_candidate_snapshot',e['base_snapshot']),client=scoped,max_cases=len(samples))
                    candidate_snapshot=outcome.get('candidate_snapshot')
                    pending=record_pending(self.library,candidate_snapshot,e['id'])
                    snapshot=validated_snapshot(self.library,domain,self.cfg)
                    with self.mutex:
                        e.update(status='done',outcome=outcome,adopted_snapshot=snapshot,result_snapshot=snapshot or e['base_snapshot'],
                                 publication_status='awaiting_validation' if pending else 'no_candidate_update',
                                 candidate_result_snapshot=candidate_snapshot or e.get('base_candidate_snapshot'),
                                 followup_required=outcome['status'] not in ('proposed','no_change'))
                        self._finish(e,started)
                    print('Strategy maintenance: '+domain+' | '+outcome['status']+' | '+Path(e['sample']).name+' | publication: '+e.get('publication_status','unchanged'),flush=True)
                    if outcome['status']=='model_failed' and getattr(self.client,'limiter',None) and self.client.limiter.stopped.is_set():
                        from tool_loop_runtime.transport import ApiFailure
                        raise ApiFailure('Maintenance API scheduling stopped; completed evidence retained',fatal=True)
                except Exception as exc:
                    # Publication persistence failures must not be disguised as a
                    # completed no-op: recover from the durable event/receipt.
                    if e['status']=='done':raise
                    with self.mutex:
                        e.update(status='failed',error=type(exc).__name__+': '+str(exc),result_snapshot=e['base_snapshot'],followup_required=True)
                        self._finish(e,started)
                    print('Strategy maintenance retained previous version: '+domain+' | '+str(exc),flush=True)

    def _finish(self,e,started):
        e['maintenance_seconds']=round(time.monotonic()-started,6);self._event(e)
        self.state['domains'][e['domain']]={'snapshot':e['result_snapshot'],'candidate_snapshot':e.get('candidate_result_snapshot',e.get('base_candidate_snapshot')),'consumed':e['sequence']};self._save()

    def summary(self):
        with closing(sqlite3.connect(self.index)) as db:
            counts=dict(db.execute('SELECT status,count(*) FROM events GROUP BY status'))
            waiting=db.execute('SELECT COUNT(*) FROM followup_candidates f LEFT JOIN followup_links l ON f.id=l.source_id WHERE l.source_id IS NULL').fetchone()[0]
            allocated=db.execute('SELECT COUNT(*) FROM followup_links').fetchone()[0]
        from collections import Counter
        publication=dict(Counter(e.get('publication_status','legacy_or_failed') for e in self.events()))
        return {'counts':counts,'publication_counts':publication,'domains':deepcopy(self.state['domains']),
                'followup':{'waiting_for_later_task':waiting,'allocated_once':allocated,
                            'scope':'Review opportunities, not verified resolutions; no additional model calls scheduled.'}}
