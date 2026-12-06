"""Evidence, strategy and evaluation CLI; only explicit maintain calls a model."""
from __future__ import annotations

import argparse
import json

from strategy_runtime.trace_reader import TraceReader
from strategy_runtime.library import StrategyLibrary
from strategy_runtime.storage import read
from strategy_runtime.validation import EvaluationStore, grouped_split, comparison_identity
from strategy_runtime.scoring import score_registered, evaluate_registered
from strategy_runtime.release import Publisher
from strategy_runtime.maintenance import run_batch, verify_receipt
from strategy_runtime.assessment import assess_generation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', help='Sample directory under a run (required for evidence commands)')
    sub = parser.add_subparsers(dest='command', required=True)
    events = sub.add_parser('events')
    events.add_argument('--role')
    events.add_argument('--kind')
    events.add_argument('--offset', type=int, default=0)
    events.add_argument('--limit', type=int, default=20)
    event = sub.add_parser('event')
    event.add_argument('event_id')
    event.add_argument('--fields', nargs='+')
    event.add_argument('--max-chars', type=int, default=16000)
    ancestry = sub.add_parser('ancestry')
    ancestry.add_argument('event_id')
    ancestry.add_argument('--max-events', type=int, default=100)
    artifact = sub.add_parser('artifact')
    artifact.add_argument('sha256')
    artifact.add_argument('--offset', type=int, default=0)
    artifact.add_argument('--max-chars', type=int, default=4000)
    diff = sub.add_parser('diff')
    diff.add_argument('left')
    diff.add_argument('right')
    diff.add_argument('--max-chars', type=int, default=8000)
    sub.add_parser('rebuild-index')
    sub.add_parser('import-legacy')
    put = sub.add_parser('library-put')
    put.add_argument('--library', required=True)
    put.add_argument('--entry', required=True)
    snapshot = sub.add_parser('library-snapshot')
    snapshot.add_argument('--library', required=True)
    snapshot.add_argument('--versions', nargs='*', default=[])
    snapshot.add_argument('--purpose', choices=['engineering','validation'], required=True)
    snapshot.add_argument('--review-ref', required=True)
    index = sub.add_parser('library-index')
    index.add_argument('--library', required=True)
    split = sub.add_parser('eval-split')
    split.add_argument('--store', required=True); split.add_argument('--source', required=True)
    split.add_argument('--seed', required=True)
    split.add_argument('--generation', type=float, required=True)
    split.add_argument('--validation', type=float, required=True)
    split.add_argument('--test', type=float, required=True)
    protocol = sub.add_parser('eval-freeze')
    protocol.add_argument('--store', required=True); protocol.add_argument('--protocol', required=True)
    identity = sub.add_parser('eval-identity')
    identity.add_argument('--run-root', required=True)
    register = sub.add_parser('eval-register')
    register.add_argument('--store', required=True); register.add_argument('--protocol-id', required=True)
    register.add_argument('--arm', choices=['control','candidate'], required=True)
    register.add_argument('--run-root', required=True)
    evaluate = sub.add_parser('eval-pair')
    evaluate.add_argument('--store', required=True); evaluate.add_argument('--protocol-id', required=True)
    evaluate.add_argument('--input', required=True)
    score = sub.add_parser('eval-score')
    score.add_argument('--store', required=True); score.add_argument('--registration-id', required=True)
    score.add_argument('--scorer', required=True); score.add_argument('--references', required=True)
    score.add_argument('--timeout-seconds', type=int, default=300)
    bound = sub.add_parser('eval-bound')
    bound.add_argument('--store', required=True); bound.add_argument('--protocol-id', required=True)
    bound.add_argument('--control-scoring', required=True); bound.add_argument('--candidate-scoring', required=True)
    bound.add_argument('--maintenance-cost', required=True, help='JSON file containing explicit calls and tokens')
    for name in ('release-publish','release-rollback'):
        release = sub.add_parser(name)
        release.add_argument('--library', required=True); release.add_argument('--store', required=True)
        release.add_argument('--operation-id', required=True)
        release.add_argument('--expected-current', help='Omit only when no release is active')
        if name=='release-publish':release.add_argument('--report-id', required=True)
        else:
            release.add_argument('--target-snapshot', required=True)
            release.add_argument('--reason', required=True)
    maintain=sub.add_parser('maintain')
    maintain.add_argument('--library',required=True);maintain.add_argument('--store',required=True)
    maintain.add_argument('--batch-dir',required=True);maintain.add_argument('--split-id',required=True)
    maintain.add_argument('--samples',required=True,help='JSON list of generation sample directories')
    maintain.add_argument('--base-snapshot');maintain.add_argument('--model-profile',required=True)
    maintain.add_argument('--runtime-config')
    maintain.add_argument('--max-cases',type=int,default=8);maintain.add_argument('--max-calls',type=int,default=4)
    maintain.add_argument('--max-reads',type=int,default=8);maintain.add_argument('--max-context-bytes',type=int,default=40000)
    maintain.add_argument('--max-evidence-bytes',type=int,default=16000)
    maintain.add_argument('--assessment-id')
    assessment=sub.add_parser('assess-generation')
    assessment.add_argument('--store',required=True);assessment.add_argument('--split-id',required=True)
    assessment.add_argument('--samples',required=True);assessment.add_argument('--scorer',required=True)
    assessment.add_argument('--references',required=True);assessment.add_argument('--metrics',required=True)
    assessment.add_argument('--timeout-seconds',type=int,default=300)
    receipt=sub.add_parser('maintenance-receipt')
    receipt.add_argument('--library',required=True);receipt.add_argument('--receipt-id',required=True)
    args = parser.parse_args()
    if args.command=='assess-generation':
        key,record=assess_generation(EvaluationStore(args.store),args.split_id,read(args.samples),args.scorer,
            args.references,read(args.metrics),timeout_seconds=args.timeout_seconds)
        print(json.dumps({'assessment_id':key,'cases':record['cases']},ensure_ascii=False,indent=2));return
    if args.command=='maintenance-receipt':
        record=verify_receipt(StrategyLibrary(args.library),args.receipt_id)
        print(json.dumps(record,ensure_ascii=False,indent=2));return
    if args.command=='maintain':
        from tool_loop_runtime.configuration import load_config
        from tool_loop_runtime.transport import RoleApiClient, load_api_keys
        cfg=load_config(args.model_profile,runtime=args.runtime_config)
        result=run_batch(StrategyLibrary(args.library),EvaluationStore(args.store),args.batch_dir,cfg,
            read(args.samples),args.split_id,args.base_snapshot,
            client=RoleApiClient(cfg,load_api_keys(cfg),args.batch_dir),max_cases=args.max_cases,
            max_calls=args.max_calls,max_reads=args.max_reads,max_context_bytes=args.max_context_bytes,
            max_evidence_bytes=args.max_evidence_bytes,assessment_id=args.assessment_id)
        print(json.dumps(result,ensure_ascii=False,indent=2));return
    if args.command.startswith('release-'):
        publisher=Publisher(StrategyLibrary(args.library),EvaluationStore(args.store))
        if args.command=='release-publish':
            result=publisher.publish(args.report_id,operation_id=args.operation_id,expected_current=args.expected_current)
        else:
            result=publisher.rollback(args.target_snapshot,operation_id=args.operation_id,
                                      expected_current=args.expected_current,reason=args.reason)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    if args.command.startswith('eval-'):
        if args.command == 'eval-identity':
            from pathlib import Path
            result = {'config_sha256': comparison_identity(read(Path(args.run_root)/'config.json'))}
        else:
            store = EvaluationStore(args.store)
            if args.command == 'eval-split':
                value = grouped_split(read(args.source), seed=args.seed,
                    fractions={'generation':args.generation,'validation':args.validation,'test':args.test})
                result = {'split_id':store.put_split(value)}
            elif args.command == 'eval-freeze':
                result = {'protocol_id':store.freeze_protocol(read(args.protocol))}
            elif args.command == 'eval-register':
                result = {'registration_id':store.register_run(args.protocol_id,args.arm,args.run_root)}
            elif args.command == 'eval-score':
                key,record=score_registered(store,args.registration_id,args.scorer,args.references,
                                           timeout_seconds=args.timeout_seconds)
                result={'scoring_id':key,'cost_issues':record['cost_issues']}
            elif args.command == 'eval-bound':
                key,report=evaluate_registered(store,args.protocol_id,args.control_scoring,args.candidate_scoring,
                                               read(args.maintenance_cost))
                result={'report_id':key,'report':report}
            else:
                key, report = store.evaluate(args.protocol_id,read(args.input))
                result = {'report_id':key,'report':report}
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    if args.command.startswith('library-'):
        library = StrategyLibrary(args.library)
        if args.command == 'library-put':
            result = {'version': library.put(read(args.entry))}
        elif args.command == 'library-snapshot':
            result = {'snapshot_id': library.snapshot(args.versions, purpose=args.purpose, review_ref=args.review_ref)}
        else:
            result = {'index': library.rebuild_index()}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if not args.sample:
        parser.error('--sample is required for evidence commands')
    reader = TraceReader(args.sample)
    if args.command == 'events':
        result = reader.list_events(role=args.role, kind=args.kind, offset=args.offset, limit=args.limit)
    elif args.command == 'event':
        result = reader.event(args.event_id, args.fields, max_chars=args.max_chars)
    elif args.command == 'ancestry':
        result = reader.ancestry(args.event_id, max_events=args.max_events)
    elif args.command == 'artifact':
        result = reader.artifact({'sha256': args.sha256}, offset=args.offset, max_chars=args.max_chars)
    elif args.command == 'diff':
        result = reader.compare({'sha256': args.left}, {'sha256': args.right}, max_chars=args.max_chars)
    elif args.command == 'rebuild-index':
        result = {'index': reader.rebuild_index()}
    else:
        result = reader.import_legacy()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
