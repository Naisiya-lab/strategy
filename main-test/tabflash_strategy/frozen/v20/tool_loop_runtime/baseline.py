"""Direct M(image, original question), using the same provider and model as the circle."""
import base64
from html import escape
import json
import mimetypes
from pathlib import Path
import time
import uuid
from . import transport, runner, recovery
from .providers import build_request
from .concurrency import run_jobs
from strategy_runtime.trace_store import TraceStore, trace_enabled


def body_for(row, cfg):
    image = Path(row['image'])
    transport.require(transport.digest(image.read_bytes()) == row['image_sha256'], 'Image changed')
    url = 'data:'+(mimetypes.guess_type(str(image))[0] or 'image/jpeg')+';base64,'+base64.b64encode(image.read_bytes()).decode('ascii')
    return build_request(cfg, 'solve', [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': row['question']}]}])


def run(cfg, name, source, limit, max_samples=0, retry_errors=False, prepare_only=False):
    root, rows, _ = runner.prepare(cfg, name, source, limit)
    transport.require(cfg['experiment']['mode'] == 'baseline', 'Expected baseline configuration')
    report(root)
    if prepare_only: return 0
    lock = runner.acquire_lock(root)
    code, progress, session, started = 0, None, None, None
    try:
        pending = [r for r in rows if recovery.needs_run(root/'samples'/r['id'], 'direct_result.json', retry_errors)]
        if max_samples: pending = pending[:max_samples]
        endpoint, env = transport.api_binding(cfg, 'solve')
        import os, getpass, sys
        key = os.environ.get(env)
        if not key and not cfg['role_apis']['solve'].get('require_key', True): key = 'EMPTY'
        if pending and not key:
            transport.require(sys.stdin.isatty(), 'Set '+env+' for noninteractive execution')
            key = getpass.getpass('API key for '+cfg['models']['solve']+' (hidden): ').strip()
            transport.require(bool(key), 'Empty API key')
        client = transport.RoleApiClient(cfg, {(endpoint,env):key} if pending else {}, root)
        completed=sum((root/'samples'/r['id']/'direct_result.json').exists() for r in rows)
        progress = transport.RunProgress(len(pending),len(rows),completed)
        client.progress = progress.show
        started = time.monotonic()
        session = {'id': 'direct_'+uuid.uuid4().hex, 'mode': 'baseline', 'started_at': transport.stamp(),
                   'concurrency': cfg.get('concurrency',{}), 'workers': client.limiter.controller.maximum,
                   'selected_ids_this_session': [r['id'] for r in pending]}
        transport.save_json(root/'sessions'/(session['id']+'.json'),session)
        saved_ids = {r["id"] for r in rows if (root/"samples"/r["id"]/"direct_result.json").exists()}
        print("Direct baseline | adaptive concurrency: " + str(client.limiter.controller.current) + "/" + str(client.limiter.controller.maximum))
        def process(row):
            failure = None
            folder = root/'samples'/row['id'];folder.mkdir(parents=True,exist_ok=True)
            evidence = TraceStore(folder) if trace_enabled(cfg) else None
            recovery.begin_retry(folder, 'direct_result.json')
            try:
                body = body_for(row,cfg); then = time.monotonic()
                fingerprint=transport.semantic_request_fingerprint(body)
                saved=folder/'direct_response.json'
                if saved.exists() and not (folder/'error.json').exists() and not retry_errors:
                    record=transport.read_json(saved)
                    transport.require(record.get('base_request_fingerprint',record['request_fingerprint'])==fingerprint,'Saved baseline request changed')
                    raw=record['raw_response']
                else:
                    request_ref, request_event = None, None
                    attempt_id = uuid.uuid4().hex
                    if evidence:
                        request_ref = evidence.save_request(body)
                        parent = evidence.latest()
                        request_event = evidence.record('model_request', 'direct', 'solve',
                            {'request_ref': request_ref, 'mode': 'baseline'}, logical_id=attempt_id,
                            parents=[parent] if parent else [])
                    raw = client.call(body,row['id'],'direct',role='solve')
                    record = {'role':'solve','stage':'direct','image_attached':True,'image_count':1,'model':cfg['models']['solve'],'image_sha256':row['image_sha256'],
                              'base_request_fingerprint':fingerprint,
                              'request_fingerprint':raw.get('_transport',{}).get('effective_request_fingerprint',fingerprint),
                              'requested_max_tokens':body.get('max_completion_tokens',body.get('max_tokens')),
                              'effective_max_tokens':raw.get('_transport',{}).get('effective_max_tokens',body.get('max_completion_tokens',body.get('max_tokens'))),
                              'seconds':round(time.monotonic()-then,3),'raw_response':raw}
                    record['attempt_id'] = attempt_id
                    if evidence:
                        record.update(request_ref=request_ref, input_event_ids=[request_event])
                        response_event = raw.get('_transport', {}).get('response_event_id')
                        if response_event:
                            record['input_event_ids'].append(response_event)
                        evidence.attempt(record)
                    transport.save_json(folder/'attempts'/('direct_'+attempt_id+'.json'),record)
                    transport.save_json(saved,record)
                choice = raw['choices'][0]; content=choice['message'].get('content')
                transport.require(isinstance(content,str), 'No text returned by baseline service')
                transport.save_json(folder/'direct_result.json',{'id':row['id'],'answer':content,'status':'answered','execution_status':'completed','finish_reason':choice.get('finish_reason'),
                                    'model_calls':1,'seconds_this_session':record['seconds'],'completed_at':transport.stamp()})
                if evidence:
                    parent = evidence.latest()
                    evidence.record('final_answer', 'direct', 'solve',
                        transport.read_json(folder/'direct_result.json'), parents=[parent] if parent else [])
                recovery.clear_error(folder)
            except (ValueError,transport.ApiFailure,KeyError,TypeError) as exc:
                fatal=isinstance(exc,transport.ApiFailure) and exc.fatal
                recovery.record_error(folder,{'id':row['id'],'message':str(exc),'type':type(exc).__name__,
                    'retryable':True,'fatal':fatal,'category':'service_failure' if fatal else 'communication_failed'})
                failure = exc
            return row, failure

        def completed(outcome):
            nonlocal code
            row, failure = outcome
            if failure is not None:
                code=1;progress.errors+=1
            else:
                saved_ids.add(row["id"]);progress.completed=len(saved_ids)
            progress.finished+=1;progress.show()
            if progress.finished % cfg.get('report_every_samples',1)==0 or progress.finished==len(pending):report(root)
            if isinstance(failure, transport.ApiFailure) and failure.fatal: raise failure

        run_jobs(pending, process, completed, client.limiter, progress)
    except KeyboardInterrupt:
        code=130
        print('\nInterrupted. In-flight responses saved; rerun the same command to resume.')
    except transport.ApiFailure:code=1
    finally:
        try:
            if progress is not None: progress.close()
            report(root)
            if session:
                session.update(ended_at=transport.stamp(), exit_code=code, interrupted=code==130,
                               elapsed_seconds=round(time.monotonic()-started,3),
                               concurrency_final=client.limiter.snapshot())
                transport.save_json(root/'sessions'/(session['id']+'.json'),session)
        finally:
            lock.unlink(missing_ok=True)
    return code


def report(root):
    root=Path(root);rows=transport.read_json(root/'selected.json');results=[];usage={};cards=[];seconds=0
    for row in rows:
        folder=root/'samples'/row['id'];result=folder/'direct_result.json'
        if result.exists():
            r=transport.read_json(result);results.append(r);seconds+=r['seconds_this_session']
            for k,v in transport.read_json(folder/'direct_response.json')['raw_response'].get('usage',{}).items():
                if type(v) is int:usage[k]=usage.get(k,0)+v
        else:r={'answer':'pending/error'}
        if len(cards)<100:cards.append('<article><h2>'+escape(row['id'])+'</h2><pre>'+escape(row['question'])+'</pre><pre>'+escape(r['answer'])+'</pre></article>')
    summary={'selected':len(rows),'completed':len(results),'errors':sum((root/'samples'/r['id']/'error.json').exists() for r in rows),
             'successful_response_seconds':round(seconds,3),'api_usage':usage,'note':'Direct model baseline; no correctness judgment.'}
    transport.save_json(root/'results.json',results);transport.save_json(root/'summary.json',summary)
    (root/'predictions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in results),encoding='utf-8')
    (root/'review.html').write_text('<meta charset="utf-8"><style>pre{white-space:pre-wrap}article{border-bottom:1px solid #aaa}</style><h1>Direct model baseline</h1><pre>'+escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'+''.join(cards),encoding='utf-8')
    return summary
