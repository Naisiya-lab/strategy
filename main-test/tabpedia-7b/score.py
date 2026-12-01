"""Offline MMTab notebook metrics. No model calls; no answer rewriting."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import sys
import warnings
from report import group_order, write_report as base_write_report
from data import OFFICIAL_PROTOCOL, official_coverage
import normalization

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT/'scoring_source'


def write_report(groups, out, coverage=None):
    base_write_report(groups, out, model='TabPedia-7B')
    if any(g.get('rce_zero_division_guard') for g in groups):
        path = out / 'METRICS.md'
        with path.open('a', encoding='utf-8') as f:
            f.write('\nRCE scoring guard: zero denominators return 0; events are recorded in metrics.json. '
                    'Official matching and denominator construction are otherwise unchanged. '
                    'Unparseable outputs are not evidence of correct extraction.\n')
    if coverage:
        path = out / 'METRICS.md'
        text = path.read_text(encoding='utf-8')
        path.write_text('Evaluation scope: ' + coverage['scope'] + '. Protocol: '
                        + coverage['protocol'] + '.\n\n' + text, encoding='utf-8')

# Hash the frozen source after CRLF -> LF normalization. Git normalizes text
# on Windows/Linux; verify content without treating line endings as edits.
NOTEBOOK_HASH = '81b8a5fc48a11fc06d699833c94715b075e015f92b383558f70d1fe41d659aca'


def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)


@lru_cache(maxsize=2)
def functions(safe_rce=False):
    data = (OFFICIAL/'MMTab_evaluation.ipynb').read_bytes()
    if sha(data.replace(b'\r\n', b'\n')) != NOTEBOOK_HASH:
        raise ValueError('Scoring notebook hash changed')
    nb = json.loads(data)
    nodes = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        for i in (2,10,12):
            nodes.extend(n for n in ast.parse(''.join(nb['cells'][i]['source'])).body
                         if isinstance(n, ast.FunctionDef))
    if safe_rce:
        class GuardDivision(ast.NodeTransformer):
            def visit_BinOp(self, node):
                self.generic_visit(node)
                if isinstance(node.op, ast.Div):
                    return ast.copy_location(ast.Call(func=ast.Name(id='safe_divide', ctx=ast.Load()),
                        args=[node.left, node.right], keywords=[]), node)
                return node
        nodes = [GuardDivision().visit(n) if n.name == 'evaluate_rce_questions' else n for n in nodes]
    guards = []
    def safe_divide(numerator, denominator):
        if denominator == 0:
            guards.append({'numerator':numerator, 'denominator':denominator})
            return 0.0
        return numerator / denominator
    ns = {'re':re, 'json':json, 'eval':ast.literal_eval,
          'safe_divide':safe_divide, 'zero_denominator_events':guards}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), 'frozen_official_functions', 'exec'), ns)
    return ns


def official_group(task, benchmark, rows, gold, tables, safe_rce=False):
    from sacrebleu.metrics import BLEU
    ns = dict(functions(safe_rce))
    # Functions share their original globals; use a fresh binding for this call.
    captured, log = {}, []
    def capture(*args, **kw):
        log.append(' '.join(map(str,args)))
        label = str(args[0]).strip().rstrip(':') if args else ''
        metric_label = any(w in label.lower() for w in ('accuracy','precision','recall','f1'))
        if len(args)==2 and metric_label and isinstance(args[1], (float,int)):
            value = float(args[1])
            if math.isfinite(value): captured[str(args[0]).strip().rstrip(':')] = value
        elif len(args)==2 and hasattr(args[1], 'score'):
            captured['BLEU score'] = float(args[1].score)
    shared = functions(safe_rce)
    shared['zero_denominator_events'].clear()
    shared.update(print=capture, BLEU=BLEU, item_id_to_test_item=gold, table_id_to_test_table=tables)
    if task in ('TQA','TFV'):
        name = ('evaluate_text_generation_questions' if benchmark=='FeTaQA' else
                'evaluate_tabmcq_questions' if benchmark=='TabMCQ' else 'evaluate_tqa_questions')
    elif task=='T2T': name='evaluate_text_generation_questions'
    else:
        name = {'TSD':'evaluate_tsd_questions','TCE':'evaluate_tce_questions',
                'TCL':'evaluate_tcl_questions','RCE':'evaluate_rce_questions',
                'MCD':'evaluate_mcd_questions'}[task.removeprefix('OOD_')]
    error = None
    try:
        ns[name](benchmark, [dict(r) for r in rows])
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    return {'metrics':captured, 'official_log':log, 'scoring_error':error,
            'zero_denominator_events':list(shared['zero_denominator_events']),
            'rce_zero_division_guard':safe_rce and task.removeprefix('OOD_') == 'RCE'}


def teds_one(job):
    sid, item, answer = job
    sys.path.insert(0,str(OFFICIAL))
    from metric import TEDS
    ns = functions()
    if not answer.strip(): return sid, {'score':0., 'error':'Empty prediction'}
    try:
        kind = item['original_query_type']; gold = item['output']
        if 'HTML' in kind:
            text = answer.replace('\n','')
            if '<body' in text: text = re.findall('<body.*',text)[0]
            elif '<table' in text: text = re.findall('<table.*',text)[0]
            else: return sid, {'score':0., 'error':'No HTML table in prediction',
                              'error_kind':'invalid_prediction'}
            ph, gh = ns['wrap_html_table'](text), ns['wrap_html_table'](gold)
        elif 'Latex' in kind:
            ph, gh = ns['convert_latex_table_to_html'](answer), ns['convert_latex_table_to_html'](gold)
        else:
            ph, gh = ns['convert_markdown_table_to_html'](answer), ns['convert_markdown_table_to_html'](gold)
        value = TEDS(n_jobs=1).evaluate(ph,gh)
        if not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('No finite TEDS result')
        if not 0 <= value <= 1:
            return sid, {'score':0., 'raw_score':float(value),
                         'error':'TEDS outside [0, 1]', 'error_kind':'metric_out_of_range'}
        return sid, {'score':float(value), 'error':None}
    except Exception as exc:
        return sid, {'score':0., 'error':type(exc).__name__+': '+str(exc)}


def aggregate_teds(items, gold, results):
    groups = defaultdict(list)
    for row in items:
        sid = row['question_id']
        kind = gold[sid]['original_query_type'].lower()
        fmt = 'HTML' if 'html' in kind else 'LaTeX' if 'latex' in kind else 'Markdown'
        groups[fmt].append(results[sid])
    breakdown = {fmt: {'n': len(values),
                       'parse_or_compute_errors': sum(bool(v['error']) for v in values),
                       'teds': sum(v['score'] for v in values)/len(values)}
                 for fmt, values in groups.items()}
    metrics = {fmt+'_TEDS': breakdown[fmt]['teds']
               for fmt in ('HTML', 'Markdown', 'LaTeX') if fmt in breakdown}
    return metrics, breakdown


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=ROOT/'outputs/official-v2-full')
    ap.add_argument('--data-root',type=Path)
    ap.add_argument('--normalization', choices=('v2', 'raw'), default='v2',
                    help='V2 symmetric representation rules (default), or untouched official scoring')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--report-only',action='store_true',help='Reformat existing complete metrics.json without recomputing scores')
    args=ap.parse_args()
    if args.workers<1: ap.error('workers must be positive')
    run=args.run.resolve(); manifest=read(run/'manifest.json')
    if manifest.get('identity', {}).get('backend') == 'mock':
        raise ValueError('Mock outputs are plumbing tests, not model predictions; scoring refused')
    metric_dir = 'metrics_normalized_repaired' if args.normalization == 'v2' else 'metrics'
    if args.report_only:
        saved=read(run/metric_dir/'metrics.json')
        if not saved.get('complete'): raise ValueError('Metrics are incomplete; cannot report-only')
        if saved['provenance']['manifest_sha256'] != sha((run/'manifest.json').read_bytes()):
            raise ValueError('Metrics do not belong to this manifest')
        write_report(saved['groups'],run/metric_dir,saved['provenance'].get('coverage'))
        print('Saved:',run/metric_dir/'METRICS.md')
        return
    data=args.data_root or Path(manifest['config']['data_root'])
    ann=data/manifest['config']['annotation']; raw=ann.read_bytes()
    if sha(raw)!=manifest['annotation_sha256']: raise ValueError('Annotation differs from run')
    gold={r['item_id']:r for r in json.loads(raw)}
    tables={r['image_id']:r for r in read(data/'MMTab-eval_test_tables_23K.json')}
    rows=manifest['rows']; ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate manifest ID')
    is_official = manifest['config'].get('protocol') == OFFICIAL_PROTOCOL
    expected = {sid for sid, r in gold.items() if r['task_type'] == 'TQA'} if manifest['config'].get('protocol') == 'official-v1' else set(gold)
    if not set(ids) <= expected:
        raise ValueError('Run contains IDs outside its declared evaluation scope')
    if manifest['mode']=='full' and set(ids)!=expected:
        raise ValueError('Full run does not cover all annotations in its declared scope')
    if is_official and manifest.get('coverage') != official_coverage(list(gold.values())):
        raise ValueError('Official coverage does not match annotations')
    predictions={}; states={}; groups=defaultdict(list)
    for r in rows:
        sid=r['id']; p=run/'samples'/(sha(sid.encode())+'.json')
        if not p.exists(): raise ValueError('Incomplete run; missing '+sid)
        result=read(p)
        if result['id']!=sid: raise ValueError('Result ID mismatch')
        predictions[sid]=result.get('answer','') if result['status']=='ok' else ''
        states[sid]={'status':result['status'],'finish_reason':result.get('finish_reason')}
        task=r['task_type']; benchmark=r['dataset_name'] if task in ('TQA','TFV','T2T') else task
        groups[(task,benchmark)].append({'question_id':sid,'text':predictions[sid]})
    source_hashes={p.name:sha(p.read_bytes()) for p in OFFICIAL.iterdir() if p.is_file()}
    provenance={'manifest_sha256':sha((run/'manifest.json').read_bytes()),'sources':source_hashes,
                'script_sha256':sha(Path(__file__).read_bytes()),
                'dependencies':{k:version(k) for k in ('sacrebleu','apted','Distance','lxml','tqdm')}}
    provenance['coverage'] = manifest.get('coverage')
    out=run/metric_dir; out.mkdir(exist_ok=True)
    reports=[]
    audits=[]
    provenance['annotation_sha256'] = sha(raw)
    provenance['tables_sha256'] = sha((data/'MMTab-eval_test_tables_23K.json').read_bytes())
    provenance['predictions_sha256'] = sha(json.dumps(predictions,sort_keys=True,ensure_ascii=False).encode())
    provenance['normalization'] = args.normalization
    provenance['normalizer_version'] = normalization.VERSION if args.normalization == 'v2' else None
    provenance['normalizer_sha256'] = sha(Path(normalization.__file__).read_bytes())
    provenance['normalization_sources'] = normalization.SOURCE_SHA256
    provenance['bleu_lowercase'] = False
    for (task,benchmark),items in sorted(groups.items(),key=lambda pair:group_order(pair[0])):
        print('Scoring',task,benchmark,len(items),flush=True)
        report={'task':task,'benchmark':benchmark,'n':len(items),
                'execution_errors':sum(states[r['question_id']]['status']!='ok' for r in items),
                'truncated':sum(states[r['question_id']]['finish_reason']=='length' for r in items)}
        if args.normalization == 'v2':
            normalized, refs, source_tables, detail = normalization.normalize_group(task,benchmark,items,gold,tables)
            audits.extend(detail)
        if benchmark=='ToTTo':
            report.update(metrics={},scoring_error='ToTTo test references unavailable; official external evaluation required')
        elif task=='TR':
            cache=out/'teds_cache'; cache.mkdir(exist_ok=True)
            results={}; todo=[]; paths={}
            for r in items:
                sid=r['question_id']
                key=sha(json.dumps([gold[sid],r['text'],provenance],sort_keys=True).encode())
                paths[sid]=cache/(key+'.json')
                if paths[sid].exists(): results[sid]=read(paths[sid])
                else: todo.append((sid,gold[sid],r['text']))
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for sid,value in pool.map(teds_one,todo,chunksize=1):
                    results[sid]=value; write(paths[sid],value)
                    if len(results)%100==0: print('TEDS',len(results),'/',len(items),flush=True)
            report['metrics'], report['format_breakdown'] = aggregate_teds(items,gold,results)
            report['TEDS_all_samples']=sum(v['score'] for v in results.values())/len(items)
            report['teds_parse_or_compute_errors']=sum(bool(v['error']) for v in results.values())
            report['scoring_error']=None
            write(out/'teds_per_sample.json',results)
        else:
            if args.normalization == 'v2':
                report.update(official_group(task,benchmark,normalized,refs,source_tables,safe_rce=True))
            else:
                report.update(official_group(task,benchmark,items,gold,tables))
        reports.append(report)
        write(out/'metrics.json',{'provenance':provenance,'groups':reports,'complete':False})
    write(out/'metrics.json',{'provenance':provenance,'groups':reports,'complete':True})
    if args.normalization == 'v2':
        write(out/'normalization_detail.json', audits)
    write_report(reports,out,manifest.get('coverage'))
    print('Saved:',out/'METRICS.md',flush=True)


if __name__=='__main__': main()
