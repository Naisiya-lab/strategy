"""One publisher, immutable release records, atomic batch-boundary pointer changes."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path

from .storage import atomic_json, digest, immutable_json, read, safe_id
from .scoring import evaluate_registered
from .maintenance import verify_receipt
from .compatibility import execution_binding


class Publisher:
    def __init__(self, library, evaluations):
        self.library=library
        self.evaluations=evaluations

    @contextmanager
    def lock(self):
        self.library.root.mkdir(parents=True,exist_ok=True)
        path=self.library.root/'publish.lock'
        try:
            with path.open('x',encoding='utf-8') as file:file.write(str(os.getpid()))
        except FileExistsError as exc:
            raise ValueError('Publisher locked; verify its owner before removing a stale lock') from exc
        try:yield
        finally:path.unlink(missing_ok=True)

    def current(self):
        path=self.library.root/'current.json'
        return read(path) if path.exists() else {'snapshot_id':None,'operation_id':None}

    def _commit(self, operation_id, operation, snapshot, expected_current, evidence):
        operation_id=safe_id(operation_id)
        snapshot_id=digest(snapshot)
        record={'operation_id':operation_id,'operation':operation,'snapshot_id':snapshot_id,
                'previous_snapshot':expected_current,'evidence':evidence}
        record_path=self.library.root/'releases'/(operation_id+'.json')
        if record_path.exists() and read(record_path)!=record:
            raise ValueError('Release operation ID already used for another operation')
        current=self.current()
        if current=={'snapshot_id':snapshot_id,'operation_id':operation_id}:
            return record
        if current['snapshot_id']!=expected_current:
            raise ValueError('Active snapshot changed; release must be replanned at the batch boundary')
        immutable_json(self.library.root/'snapshots'/(snapshot_id+'.json'),snapshot)
        immutable_json(record_path,record)
        # A crash here leaves the old pointer valid. Repeating the same operation completes it.
        atomic_json(self.library.root/'current.json',{'snapshot_id':snapshot_id,'operation_id':operation_id})
        return record

    def publish(self, report_id, *, operation_id, expected_current):
        with self.lock():
            report=self.evaluations.get('reports',report_id)
            if not report.get('release_eligible') or not report.get('bound_scorings'):
                raise ValueError('Only bound, passing validation reports can publish')
            scoring=report['bound_scorings']
            checked_id,_=evaluate_registered(self.evaluations,report['protocol_id'],scoring['control'],
                                             scoring['candidate'],report['maintenance_cost'])
            if checked_id!=report_id:
                raise ValueError('Validation evidence no longer matches the release report')
            candidate=self.library.bundle(report['candidate_snapshot'])
            if candidate['snapshot']['purpose']!='validation':
                raise ValueError('Release requires a dedicated validation snapshot')
            receipts={rid:verify_receipt(self.library,rid) for rid in candidate['snapshot'].get('maintenance_receipts',[])}
            protocol=self.evaluations.get('protocols',report['protocol_id'])
            if any(receipt['split_id']!=protocol['split_id'] for receipt in receipts.values()):
                raise ValueError('Maintenance and validation must use the same frozen grouped split')
            covered={v for receipt in receipts.values() for v in receipt['created_versions']}
            generated={v for v,e in candidate['entries'].items() if e['origin']=='maintenance_candidate'}
            if not generated<=covered:
                raise ValueError('Automatic maintenance candidates require their original cost/evidence receipts')
            batch_receipts=candidate['snapshot'].get('batch_maintenance_receipts',[])
            if not set(batch_receipts)<=set(receipts):raise ValueError('Missing batch maintenance receipts')
            if any(not receipt['cost_complete'] for receipt in receipts.values()):
                raise ValueError('Maintenance costs remain unknown')
            if any(report['maintenance_cost'][key]<sum(receipts[rid][key] for rid in batch_receipts) for key in ('calls','tokens')):
                raise ValueError('Validation undercounts actual batch maintenance cost')
            scored_candidate=self.evaluations.get('scorings',scoring['candidate'])
            registration=self.evaluations.get('registrations',scored_candidate['registration_id'])
            run_root=Path(registration['run_root'])
            validated_run=read(run_root/'config.json')
            binding=execution_binding(validated_run['config'],read(run_root/'prompts_snapshot.json'),
                                      validated_run['implementation_sha256'])
            snapshot={'schema':'strategy_snapshot_v1','purpose':'production',
                      'versions':candidate['snapshot']['versions'],
                      'review_ref':candidate['snapshot']['review_ref'],
                      'validated_candidate':candidate['snapshot_id'],'validation_report':report_id,
                      'execution_binding':binding}
            if receipts:
                snapshot['maintenance_receipts']=sorted(receipts)
                snapshot['batch_maintenance_receipts']=batch_receipts
            return self._commit(operation_id,'publish',snapshot,expected_current,
                                {'validation_report':report_id,'evaluation_store':str(self.evaluations.root.resolve())})

    def rollback(self, target_snapshot, *, operation_id, expected_current, reason):
        if not isinstance(reason,str) or not reason.strip():
            raise ValueError('Rollback reason required')
        with self.lock():
            target=self.library.bundle(target_snapshot)
            if target['snapshot']['purpose']!='production':
                raise ValueError('Rollback target must be a previously published production snapshot')
            if not any(read(p)['snapshot_id']==target_snapshot for p in (self.library.root/'releases').glob('*.json')):
                raise ValueError('Target has no release history')
            snapshot=dict(target['snapshot'],rollback_of=target_snapshot,rollback_reason=reason)
            return self._commit(operation_id,'rollback',snapshot,expected_current,
                                {'target_snapshot':target_snapshot,'reason':reason})
