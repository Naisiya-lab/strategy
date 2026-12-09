"""Bounded maintenance-only recall of immutable, prior-batch observations.

No gold labels, external runs, concurrent batch records or answer instructions.
Checker reports remain hypotheses, including when their status is passed.
"""
import json
from pathlib import Path
from . import transport
from .durable_memory import tokens


def archive(root, index, rows):
    records = []
    for row in rows:
        folder = root/'samples'/row['id']
        path = folder/'maintenance_context.json'
        if not path.exists():
            continue
        context = transport.read_json(path)
        records.append({'sample_id': row['id'], 'question': row['question'],
            'question_hash': transport.digest(row['question'].encode()),
            'image_hash': row.get('image_sha256'), 'batch': index,
            'judgment': context.get('effective_judgment'),
            'execution_status': context.get('execution_status'),
            'failed_requests': context.get('failed_requests', []),
            'roles': context.get('actual_role_calls', []),
            'context_sha256': transport.digest(path.read_bytes())})
    path = root/'controller_learning'/'trajectories'/f'batch_{index:04d}.json'
    if path.exists() and transport.read_json(path) != records:
        raise ValueError('Committed trajectory archive changed')
    transport.save_json(path, records)


def retrieve(root, row, context, before_batch, limit=4, max_bytes=14000):
    query = tokens(row['question'] + ' ' + json.dumps(context.get('effective_judgment'),ensure_ascii=False))
    candidates = []
    for index in range(before_batch):
        path = root/'controller_learning'/'trajectories'/f'batch_{index:04d}.json'
        if not path.exists():
            raise ValueError('Missing committed trajectory index: ' + str(index))
        for record in transport.read_json(path):
            same = (record['sample_id'] == row['id'] and
                    record['question_hash'] == transport.digest(row['question'].encode()) and
                    record.get('image_hash') == row.get('image_sha256'))
            terms = tokens(record['question'] + ' ' + json.dumps(record.get('judgment'),ensure_ascii=False))
            score = len(query & terms) / max(1, len(query | terms))
            if same or score >= .08:
                candidates.append((same, score, record))
    candidates.sort(key=lambda v:(-int(v[0]),-v[1],v[2]['sample_id']))
    # Reserve one contrasting checker outcome when available. Neither is truth.
    ranked = candidates[:1]
    if ranked:
        status = (ranked[0][2].get('judgment') or {}).get('status')
        contrast = next((r for r in candidates[1:] if (r[2].get('judgment') or {}).get('status') != status), None)
        if contrast: ranked.append(contrast)
    ranked += [r for r in candidates if r not in ranked]
    result = []
    for same, score, record in ranked:
        if len(result) >= limit: break
        path = root/'samples'/record['sample_id']/'maintenance_context.json'
        if transport.digest(path.read_bytes()) != record['context_sha256']:
            raise ValueError('Historical trajectory checksum mismatch')
        source = transport.read_json(path)
        excerpt = {k:source.get(k) for k in ('task','final_answer','candidate_history','effective_judgment',
            'actual_role_decisions','failed_requests','repair_execution','execution_status','termination_reason')}
        item = {'trajectory_ref':f"history:{record['batch']}:{record['sample_id']}",
                'same_sample':same, 'similarity':round(score,4), 'excerpt':excerpt,
                'boundary':'Historical observation only; not current answer evidence or verified success.'}
        if len(json.dumps(result+[item],ensure_ascii=False).encode()) <= max_bytes:
            result.append(item)
    return result


def enrich(task, context):
    root = task.folder.parent.parent
    snapshot = task.folder/'maintenance_context.json'
    # Freeze current observations separately from retrieved material.
    if not snapshot.exists(): transport.save_json(snapshot, context)
    else: context = transport.read_json(snapshot)
    retrieval = task.folder/'maintenance_retrieval.json'
    if retrieval.exists(): history = transport.read_json(retrieval)
    else:
        history = retrieve(root, task.row, context, task.options.get('batch_index',0))
        transport.save_json(retrieval, history)
    return dict(context, historical_trajectories=history,
        attribution_instruction='Locate the earliest evidenced defect; separate evidence, framework/interface, control, routing, solution content and checker error. Unknown is valid. Compare successful-looking and failed-looking histories without treating checker verdict as truth. No history match is valid; do not invent one.')
