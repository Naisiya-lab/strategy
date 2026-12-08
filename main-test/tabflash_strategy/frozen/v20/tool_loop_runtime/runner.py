"""Bounded adaptive, frozen, resumable experiment runner. No answer scoring."""
from __future__ import annotations

from collections import Counter
from html import escape
import json
import os
from pathlib import Path
import time
import uuid

from . import transport
from .adaptive_pipeline import run_sample
from .protocol import VERSION, ProtocolError
from . import recovery
from .concurrency import run_jobs

BASE = transport.BASE
DEFAULT_SOURCE = BASE / "prepared/mmtab_eval.json"
DEFAULT_RUN = "circle_mmtab_eval"
PROMPT_NAMES = {"understand": "01_understand.txt", "select": "02_select.txt",
                "solve": "04_solve.txt", "check": "05_check.txt",
                "select_direct": "02_select_direct.txt", "solve_direct": "04_solve_direct.txt"}


def prompt_map(cfg=None):
    if cfg and cfg.get('strategy_controller', {}).get('simple_workflow'):
        folder = Path(__file__).parent / 'prompts' / 'adaptive'
        result = {role: (folder / (('evidence_' if cfg['strategy_controller'].get('evidence_contract') and role in ('strategy','select') else 'explicit_' if cfg['strategy_controller'].get('explicit_workflow') and role in ('strategy','select','check') else 'simple_') + role + '.txt')).read_text(encoding='utf-8')
                for role in ('understand', 'select', 'solve', 'check', 'strategy')}
        if cfg['strategy_controller'].get('evidence_contract'):
            from .strategy_interface import plan_interface
            result['strategy'] += '\n' + plan_interface()
        if cfg.get('tabflash_plan_format'):
            from .tabflash_formats import PLAN, JSON_PLAN, CHECK
            mode = cfg['tabflash_plan_format']
            result.update(strategy=(folder / 'tabflash_strategy_json_examples.txt').read_text(encoding='utf8')
                          if mode == 'json_examples' else PLAN if mode == 'tagged' else JSON_PLAN, check=CHECK)
        return result
    if (cfg or {}).get('execution_architecture') in ('selection_first', 'solver_first'):
        folder = Path(__file__).parent / 'prompts' / 'adaptive'
        return {role: (folder / (role + '.txt')).read_text(encoding='utf-8') for role in ('understand', 'select', 'solve', 'check')}
    folder = Path(__file__).parent / "prompts"
    prompts = {role: (folder/name).read_text(encoding="utf-8") for role, name in PROMPT_NAMES.items()}
    prompts.update({'merge_'+role:(folder/'merge_previous'/name).read_text(encoding='utf-8')
                    for role,name in PROMPT_NAMES.items()})
    for role, name in (cfg or {}).get("prompt_overrides", {}).items():
        transport.require(role in PROMPT_NAMES, "Unknown prompt role")
        path = (BASE/name).resolve()
        transport.require(path.is_relative_to(folder.resolve()) and path.is_file(), "Selector prompt must be inside runtime prompts")
        prompts[role] = path.read_text(encoding="utf-8")
    return prompts


def code_files():
    return sorted(list(Path(__file__).parent.rglob("*.py")) +
                  list((BASE/"strategy_runtime").rglob("*.py")) +
                  list((Path(__file__).parent/"prompts").rglob("*.txt")) +
                  list((BASE/"table_tools").glob("*.py")) + [BASE/"agent_circle.py", BASE/"strategy.py"])


def run_root(name):
    transport.require(transport.SAFE_ID.fullmatch(name) and name not in (".", ".."), "Unsafe run name")
    import os
    return transport.filesystem_path(Path(os.environ.get("AGENT_CIRCLE_RUNS", str(BASE / "runs"))) / name)


def acquire_lock(root):
    lock = root / "run.lock"
    try:
        with lock.open("x", encoding="utf-8") as file:
            file.write(str(os.getpid()))
    except FileExistsError as exc:
        raise ValueError("Run is locked. Verify the owning process has exited before removing: " + str(lock)) from exc
    return lock


def prepare(cfg, name=DEFAULT_RUN, source=DEFAULT_SOURCE, limit=18):
    from strategy_runtime.library import freeze_config
    from strategy_runtime.token_budget import freeze_token_budgets
    if cfg.get('strategy_controller', {}).get('enabled', False):
        from .strategy_controller import configure, freeze_memory
        configure(cfg)
        freeze_memory(cfg)
    freeze_config(cfg)
    freeze_token_budgets(cfg)
    transport.proxy_mode(cfg)
    transport.uses_image(cfg, 'select')
    transport.require(cfg.get('execution_architecture') == 'selection_first', 'This standalone folder implements selection_first only')
    limits = cfg.get('adaptive', {})
    for key in ('max_model_calls', 'reserved_check_calls', 'max_auxiliary_requests', 'max_tool_calls', 'max_context_bytes'):
        transport.require(type(limits.get(key)) is int and limits[key] > 0, 'Positive adaptive limit required: ' + key)
    transport.require(limits['max_model_calls'] > limits['reserved_check_calls'] >= 1, 'Invalid checker reserve')
    transport.require(cfg.get("loop") == {"max_rework_rounds": 1, "extraction": "rectangle_merge_closure", "coordinate_base": 1},
                      "This version supports exactly one rework round and 1-based merge-closed rectangles")
    transport.require(cfg.get("communication", {}).get("version") == VERSION, "Communication version mismatch")
    transport.require(type(limit) is int and limit > 0, "--limit must be positive")
    root = run_root(name)
    root.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(root)
    try:
        source = Path(source).resolve()
        records = transport.read_json(source)
        transport.require(len(records) >= limit, "Source has fewer samples than --limit")
        # References/solutions are excluded. Labels remain orchestration metadata,
        # and pipeline.run_sample projects them out before any role request.
        fields = ("id", "question", "image", "image_sha256", "image_lookup_error", "task_type", "dataset_name", "image_id")
        rows = [{k: item[k] for k in fields if k in item} for item in records[:limit]]
        transport.require(len({row["id"] for row in rows}) == limit, "Duplicate sample IDs")
        for row in rows:
            transport.require(transport.SAFE_ID.fullmatch(row["id"]) and row["id"] not in (".", ".."), "Unsafe sample ID")
        prompts = prompt_map(cfg)
        direct = cfg.get("experiment", {}).get("mode") == "baseline"
        snapshot = {"workflow": "direct_model_v1" if direct else VERSION, "config": cfg, "source": str(source),
                    "source_sha256": transport.digest(source.read_bytes()),
                    "selected_sha256": transport.digest(json.dumps(rows, sort_keys=True).encode()),
                    "implementation_sha256": {str(p.relative_to(BASE)): transport.digest(p.read_bytes()) for p in code_files()},
                    "note": ("Direct M(image, original question); no agent-role JSON constraint. No automatic scoring." if direct else
                             "Tool-backed U -> region request -> version-bound extraction -> text solver -> coordinate resolution -> visual check. "
                             "One checker content rework; per-role tool/image budgets with direct-model fallback. No automatic scoring.")}
        if cfg.get('strategy_controller', {}).get('simple_workflow'):
            snapshot['note'] = ('Strategy plans optional full transcription/selection and conditional supplements; '
                                'solver and checker are required. Host maps coordinates at answer handoff; '
                                'no free cell queries. One repair round, serial online maintenance. No answer scoring.')
        if (root/"config.json").exists():
            transport.require(transport.read_json(root/"config.json") == snapshot,
                              "Frozen code, prompts, config or source changed; use a new --run name")
            transport.require(transport.read_json(root/"selected.json") == rows, "Frozen samples changed")
            transport.require(transport.read_json(root/"prompts_snapshot.json") == prompts, "Frozen prompts changed")
        else:
            transport.require(not any(p.name != "run.lock" for p in root.iterdir()), "New run directory must be empty")
            transport.save_json(root/"config.json", snapshot)
            transport.save_json(root/"selected.json", rows)
            transport.save_json(root/"prompts_snapshot.json", prompts)
            for file in code_files():
                dest = root/"code_snapshot"/file.relative_to(BASE)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(file.read_bytes())
        return root, rows, prompts
    finally:
        lock.unlink(missing_ok=True)


def report(root):
    root = Path(root)
    rows = transport.read_json(root/"selected.json")
    cfg = transport.read_json(root/"config.json")["config"] if (root/"config.json").exists() else {}
    detail_limit = cfg.get("report_detail_limit", len(rows))
    done = sum((root/"samples"/r["id"]/"result.json").exists() for r in rows)
    start = max(0, done-detail_limit)
    detail_ids = {r["id"] for r in rows[start:start+detail_limit]}
    results, cards, usage = [], [], Counter()
    role_usage = {}
    verification = Counter()
    errors = 0
    tool_calls, tool_seconds = 0, 0
    independent_counts, execution_statuses = Counter(), Counter()
    for row in rows:
        folder = root/"samples"/row["id"]
        result_path = folder/"result.json"
        result = transport.read_json(result_path) if result_path.exists() else None
        if result:
            results.append(result)
            verification[str(result["verification_status"])] += 1
            execution_statuses[result.get("execution_status", "legacy")] += 1
        if (folder/"error.json").exists() or (result and result.get("execution_status") == "communication_failed"):
            errors += 1
        events = folder/"tool_events.jsonl"
        if events.exists():
            for line in events.read_text(encoding="utf-8").splitlines():
                if line:
                    event = json.loads(line)
                    tool_calls += 1
                    tool_seconds += event["seconds"]
                    independent_counts["tool_execution_retries"] += event.get("execution_retry", 0) > 0
        details = []
        for path in sorted(folder.glob("r*.json")) if row["id"] in detail_ids else []:
            record = transport.read_json(path)
            details.append("<details><summary>"+escape(path.stem)+"</summary><pre>"+
                           escape(json.dumps(record.get("output", record), ensure_ascii=False, indent=2))+"</pre></details>")
            if path.name.endswith("03_extract.json"):
                for subtable in record["subtables"]:
                    # Source HTML was sanitized by table_tool. Sandbox is an extra display boundary.
                    frame = '<style>table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px}</style>'+subtable["html"]
                    details.append('<iframe sandbox="" srcdoc="'+escape(frame, quote=True)+'"></iframe>')
        input_repair_stages = set()
        for path in folder.glob("attempts/*.json"):
            record = transport.read_json(path)
            counter = role_usage.setdefault(record["role"], Counter())
            counter["calls"] += 1
            if "_tool_repair_" in record.get("stage", ""):
                input_repair_stages.add(record["stage"])
            independent_counts["image_accesses"] += record.get("image_count", int(record.get("image_attached", False)))
            independent_counts["format_repairs"] += record.get("protocol", {}).get("format_retry_index", 0) > 0
            independent_counts["tool_queries"] += isinstance(record.get("output"), dict) and record["output"].get("action") == "inspect"
            counter["seconds"] += record["seconds"]
            tokens = record["raw_response"].get("usage", {})
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if type(tokens.get(key)) is int:
                    counter[key] += tokens[key]
            reasoning = tokens.get("completion_tokens_details", {}).get("reasoning_tokens")
            if type(reasoning) is int:
                counter["reasoning_tokens"] += reasoning
        independent_counts["tool_input_repairs"] += len(input_repair_stages)
        label = result["verification_status"] if result else "error" if (folder/"error.json").exists() else "pending"
        if row["id"] not in detail_ids:
            continue
        image = Path(row["image"]).as_uri()
        cards.append('<article data-status="'+label+'"><h2>'+escape(row["id"])+" · "+escape(row.get("task_type", ""))+"</h2>"+
                     '<p class="badge">执行核查状态：'+label+'（不是人工正确性标签）</p>'+
                     '<img loading="lazy" src="'+escape(image, quote=True)+'"><h3>原题</h3><pre>'+escape(row["question"])+
                     "</pre><h3>最终候选回答</h3><pre>"+escape(result["answer"] if result else "尚无结果")+
                     "</pre><details><summary>流程记录与终止原因</summary><pre>"+
                     escape(json.dumps(result, ensure_ascii=False, indent=2) if result else "pending")+
                     "</pre></details>"+"".join(details)+"</article>")
    for counter in role_usage.values():
        usage.update(counter)
    summary = {"selected": len(rows), "completed": len(results), "errors": errors,
               "verification_status": dict(verification), "execution_status": dict(execution_statuses), "reworked": sum(r["rework_used"] for r in results),
               "execution_counts": {"model_calls": usage.get("calls", 0), "tool_calls": tool_calls,
                                    "rework_rounds": sum(r["counts"]["rework_rounds"] for r in results), **dict(independent_counts)},
               "tool_seconds": round(tool_seconds, 6),
               "api_usage": dict(usage), "by_role": {k: dict(v) for k, v in role_usage.items()},
               "note": "No automatic accuracy calculation. passed means checker acceptance only. "
                       "Recorded response seconds are summed request durations, not end-to-end wall time. "
                       "Unreturned/failed transport attempts may have unreported provider token usage."}
    summary['execution_architecture'] = cfg.get('execution_architecture')
    if cfg.get('execution_architecture') in ('selection_first', 'solver_first'):
        # Adaptive operations use their own persisted budget ledger, not the
        # fixed pipeline's tool_events.jsonl accounting.
        summary['execution_counts']['tool_calls'] = sum(r.get('counts', {}).get('tool_calls', 0) for r in results)
        summary['execution_counts']['auxiliary_requests'] = sum(r.get('counts', {}).get('auxiliary_requests', 0) for r in results)
        summary['tool_count_source'] = 'adaptive persisted charged operations; includes failed charged attempts, excludes cache reuse'
    summary['actual_paths'] = dict(Counter(' -> '.join(step['role'] for step in r.get('actual_execution_path', [])) for r in results))
    summary['adaptive_counts'] = {name: sum(r.get('counts', {}).get(name, 0) for r in results) for name in ('model_calls', 'auxiliary_requests', 'tool_calls', 'rework_rounds')}
    summary['budget_exhausted'] = sum(r.get('termination_reason') == 'budget_exhausted' for r in results)
    transport.save_json(root/"results.json", results)
    transport.save_json(root/"summary.json", summary)
    (root/"predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in results), encoding="utf-8")
    options = "".join('<option value="'+s+'">'+s+'</option>' for s in ("passed", "needs_revision", "uncertain", "communication_failed", "tool_failed", "pending", "error"))
    page = ('<!doctype html><meta charset="utf-8"><title>Region feedback loop</title>'
            '<style>body{font-family:system-ui;margin:24px;background:#f5f7fa}article{background:white;padding:20px;margin:20px 0}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:100%;max-height:650px}iframe{width:100%;height:280px;border:0}'
            'summary{cursor:pointer;padding:8px}.badge{color:#92400e}</style>'
            '<h1>外部工具接入版：区域提取与答案反馈闭环</h1><p>模型核查通过不等于答案正确。汇总含全部样本；网页显示至多'+str(detail_limit)+'条附近样本，完整输出保存在samples目录。</p><pre>'+escape(json.dumps(summary, ensure_ascii=False, indent=2))+
            '</pre><label>核查状态 <select id="filter"><option value="all">全部</option>'+options+'</select></label>'+"".join(cards)+
            '<script>document.getElementById("filter").onchange=function(){document.querySelectorAll("article").forEach(a=>a.hidden=this.value!=="all"&&a.dataset.status!==this.value)}</script>')
    (root/"review.html").write_text(page, encoding="utf-8")
    return summary


def validate_sample_image(row):
    """Read/decode only the current sample; never hash the dataset at startup."""
    from PIL import Image
    with Image.open(row['image']) as image:
        image.load()


def image_error_result(row, folder, exc):
    error = {'id': row['id'], 'time': transport.stamp(), 'message': str(exc),
             'type': type(exc).__name__, 'retryable': False, 'fatal': False, 'category': 'input_image_error'}
    result = {'id': row['id'], 'answer': '', 'execution_status': 'input_error',
              'verification_status': 'not_checked', 'termination_reason': 'input_image_error',
              'input_error': error, 'rework_used': False,
              'counts': {'model_calls': 0, 'tool_calls': 0, 'rework_rounds': 0},
              'strategy_maintenance_pending': False, 'strategy_memory': {'status': 'failed'},
              'completed_at': transport.stamp()}
    transport.save_json(folder/'result.json', result)
    recovery.record_error(folder, error)
    return result, error


def audit_data(source, limit):
    """Explicit full image hash/decode audit, independent of experiment startup."""
    rows = transport.read_json(Path(source))[:limit]
    failures = []
    for i, row in enumerate(rows, 1):
        try:
            transport.require(transport.digest(Path(row['image']).read_bytes()) == row['image_sha256'],
                              'Image hash mismatch')
            validate_sample_image(row)
        except (OSError, ValueError) as exc:
            failures.append({'id': row['id'], 'message': str(exc), 'type': type(exc).__name__})
        if i % 100 == 0 or i == len(rows):
            print(f'Data audit: {i}/{len(rows)}; errors={len(failures)}', flush=True)
    return {'checked': len(rows), 'errors': failures, 'time': transport.stamp()}


def run(cfg, name=DEFAULT_RUN, source=DEFAULT_SOURCE, limit=18, max_samples=0, retry_errors=False, initialize=None, prepared=None):
    transport.require(type(max_samples) is int and max_samples >= 0, "--max-samples must be nonnegative")
    root, rows, prompts = prepared if prepared is not None else prepare(cfg, name, source, limit)
    lock = acquire_lock(root)
    code, session, progress = 0, None, None
    try:
        if initialize is not None:
            initialize(root, rows)
        pending = [row for row in rows if recovery.needs_run(root/"samples"/row["id"], retry_errors=retry_errors)]
        if cfg.get('strategy_controller', {}).get('batch_learning', {}).get('enabled'):
            if retry_errors:
                raise ValueError('Committed learning batches cannot be retried; use a new diagnostic run')
            # Legacy recovery automatically retries communication failures. Once
            # a learning batch has committed, retrying would change its history
            # while later samples still use the previously published memory.
            size = cfg['strategy_controller']['batch_learning']['size']
            committed = {row['id'] for i,row in enumerate(rows) if
                (root/'controller_learning'/f'batch_{i // size:04d}_commit.json').exists()}
            pending = [row for row in pending if row['id'] not in committed]
        if max_samples:
            pending = pending[:max_samples]
        online_enabled=cfg.get('online_strategy',{}).get('enabled',False)
        keys = transport.load_api_keys(cfg) if pending or online_enabled else {}
        progress = transport.RunProgress(len(pending), len(rows), sum((root/"samples"/r["id"]/"result.json").exists() for r in rows))
        client = transport.RoleApiClient(cfg, keys, root)
        client.progress = progress.show
        online=None
        if online_enabled:
            from strategy_runtime.domain_online import DomainOnlineStrategies
            online=DomainOnlineStrategies(root,cfg,client)
            online.recover(rows)
        session = {"id": uuid.uuid4().hex, "workers": client.limiter.controller.maximum, "concurrency": cfg.get("concurrency", {}), "pid": os.getpid(), "started_at": transport.stamp(),
                   "proxy_mode": transport.proxy_mode(cfg),
                   "selected_ids_this_session": [r["id"] for r in pending]}
        transport.save_json(root/"sessions"/(session["id"]+".json"), session)
        live_cfg = dict(cfg, _retry_protocol_errors=True)
        batch_snapshot = None
        batch_manager = None
        if cfg.get('strategy_controller', {}).get('batch_learning', {}).get('enabled'):
            from .controller_batches import ControllerBatches
            batch_manager = ControllerBatches(root, cfg, rows)
            if retry_errors:
                raise ValueError('Learning batches are immutable after commit; use a new run for error-retry experiments')
        print(('strategy controller -> selected roles -> solve -> check' if cfg.get('strategy_controller', {}).get('enabled') else cfg['execution_architecture']) + ' | concurrency: ' + str(client.limiter.controller.current))
        print("API proxy mode: " + transport.proxy_mode(cfg) + " (client policy; does not override TUN or system routes).")
        print('At most ONE content rework; persistent adaptive limits: ' + str(cfg['adaptive']))
        saved_ids = {row["id"] for row in rows if (root/"samples"/row["id"]/"result.json").exists()}
        def process(row):
            folder = root/"samples"/row["id"]
            recovery.begin_retry(folder)
            result, error, failure = None, None, None
            try:
                try:
                    if row.get('image_lookup_error'):
                        raise ValueError(row['image_lookup_error'])
                    validate_sample_image(row)
                    actual = transport.digest(Path(row['image']).read_bytes())
                    identity = folder / 'source_image_sha256.json'
                    if row.get('image_sha256', actual) != actual or (identity.exists() and transport.read_json(identity) != actual):
                        raise ValueError('Sample image changed')
                    transport.save_json(identity, actual)
                    row = dict(row, image_sha256=actual)
                except (OSError, ValueError) as exc:
                    result, error = image_error_result(row, folder, exc)
                    transport.log(root/'run.log', row['id']+' INPUT IMAGE ERROR '+str(exc))
                    return row, result, error, None
                sample_cfg = live_cfg  # Adaptive graph and persistent ledger replace legacy linear retry plans.
                if batch_manager is not None:
                    sample_cfg = batch_manager.bind(live_cfg, batch_snapshot)
                if online is not None:
                    sample_cfg=online.bind(folder,sample_cfg,row)
                elif sample_cfg.get('strategy',{}).get('domain_filter'):
                    from strategy_runtime.frozen_domain import bind_frozen_domain
                    sample_cfg=bind_frozen_domain(sample_cfg,row,folder)
                result = run_sample(row, folder, sample_cfg, prompts, client, root/"run.log")
                recovery.finish_tool_retry(folder)
                error = result.get("communication_error")
                if error:
                    recovery.record_error(folder, error)
                else:
                    recovery.clear_error(folder)
            except (ValueError, transport.ApiFailure, KeyError, TypeError) as exc:
                failure = exc
                fatal = isinstance(exc, transport.ApiFailure) and exc.fatal
                error = {"id": row["id"], "time": transport.stamp(), "message": str(exc), "type": type(exc).__name__,
                         "retryable": True, "fatal": fatal, "category": "service_failure" if fatal else "execution_error"}
                recovery.record_error(folder, error)
                transport.log(root/"run.log", row["id"]+" ERROR "+str(exc))
            return row, result, error, failure

        def completed(outcome):
            nonlocal code
            row, result, error, failure = outcome
            if error:
                progress.errors += 1
                code = 1
            if result is not None:
                saved_ids.add(row["id"])
                progress.completed = len(saved_ids)
                if online is not None:
                    online.enqueue(root/"samples"/row['id'])
            elif online is not None:
                online.enqueue(root/"samples"/row['id'])
            progress.finished += 1
            progress.show()
            if isinstance(failure, transport.ApiFailure) and failure.fatal:
                raise failure

        if batch_manager is not None:
            pending_ids = {r['id'] for r in pending}
            for start in range(0, len(rows), batch_manager.size):
                members = rows[start:start + batch_manager.size]
                batch_snapshot = batch_manager.snapshot(start // batch_manager.size, members)
                jobs = [r for r in members if r['id'] in pending_ids]
                print(f"Learning batch {start // batch_manager.size + 1}: {len(jobs)} pending, {len(batch_snapshot['memory'])} candidate experiences; snapshot {batch_snapshot['memory_sha256'][:12]}")
                run_jobs(jobs, process, completed, client.limiter, progress, keep_limiter=True)
                if batch_manager.commit(batch_snapshot) is None:
                    print('Batch incomplete; later batches deferred. Resume this run to continue.')
                    break
        elif online is not None or cfg.get('domain_scheduling',False):
            from .domain_scheduler import run_domain_jobs
            def maintained(domain):
                if online is not None:online.drain(domain)
            def timing(row,value):
                transport.save_json(root/'samples'/row['id']/'runtime_timing.json',value)
            recovery_domains={e['domain'] for e in online.events(statuses=('pending','working'))} if online else ()
            run_domain_jobs(pending,process,completed,maintained,client.limiter,progress,
                            recovery_domains=recovery_domains,record=timing)
            if online:transport.save_json(root/'online'/'summary.json',online.summary())
        else:
            run_jobs(pending, process, completed, client.limiter, progress)
    except KeyboardInterrupt:
        code = 130
        print("\nInterrupted. Completed responses/stages are retained; rerun the same command to resume.")
        transport.log(root/"run.log", "Interrupted; saved stages retained")
    except transport.ApiFailure as exc:
        code = 1
        print("\nStopped for fatal API/account or prolonged outage failure: "+str(exc))
    finally:
        try:
            if progress is not None:
                progress.close()
            if session:
                session.update(ended_at=transport.stamp(), exit_code=code, interrupted=code == 130, concurrency_final=client.limiter.snapshot())
                transport.save_json(root/"sessions"/(session["id"]+".json"), session)
            print("\nLog: "+str(root/"run.log")+"\nSample results: "+str(root/"samples"))
            if progress is not None:
                print(f'Saved sample results: {progress.completed}/{len(rows)}. Reports are manual (--report).')
                if code == 0 and progress.completed < len(rows):
                    code = 2
        finally:
            lock.unlink(missing_ok=True)
    return code
