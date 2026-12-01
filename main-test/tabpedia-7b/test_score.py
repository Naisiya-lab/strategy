import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('qwen_score',Path(__file__).with_name('score.py'))
score=importlib.util.module_from_spec(spec);spec.loader.exec_module(score)


class ScoreTest(unittest.TestCase):
    def test_answer_key_case_and_conflicts(self):
        self.assertEqual(score.normalization.extract('{"Answer":"42"}')[0], ['42'])
        self.assertIsNone(score.normalization.extract('{"answer":"42","Answer":"43"}')[0])

    def test_out_of_range_teds_preserves_raw_value(self):
        sys.path.insert(0,str(score.OFFICIAL))
        with patch('metric.TEDS.evaluate',return_value=-0.1):
            _, r=score.teds_one(('x',{'original_query_type':'HTML','output':'<table></table>'},'<table></table>'))
        self.assertEqual(r['score'],0)
        self.assertEqual(r['raw_score'],-0.1)
        self.assertEqual(r['error_kind'],'metric_out_of_range')

    def test_rce_guard_zero_predictions_and_zero_overlap(self):
        gold={'a':{'image_id':'im'}}
        tables={'im':{'table_rows':[['x','y'],['z','w']]}}
        for answer in ['bounding box [0.1,0.2,0.3,0.4]',
                       '{"row_id":1,"cell_list":["wrong"]}{"column_id":1,"cell_list":["wrong"]}']:
            rows=[{'question_id':'a','text':answer}]
            raw=score.official_group('RCE','RCE',rows,gold,tables)
            self.assertIn('ZeroDivisionError',raw['scoring_error'])
            fixed=score.official_group('RCE','RCE',rows,gold,tables,safe_rce=True)
            self.assertIsNone(fixed['scoring_error'])
            self.assertEqual(fixed['metrics']['Row-level F1'],0)
            self.assertEqual(fixed['metrics']['Column-level F1'],0)
            self.assertTrue(fixed['zero_denominator_events'])
        rows=[{'question_id':'a','text':'{"row_id":1,"cell_list":["x","y"]}{"column_id":1,"cell_list":["x","z"]}'}]
        self.assertEqual(score.official_group('RCE','RCE',rows,gold,tables)['metrics'],
                         score.official_group('RCE','RCE',rows,gold,tables,safe_rce=True)['metrics'])

    def test_no_html_is_invalid_prediction_not_invented_table(self):
        _, result=score.teds_one(('a',{'original_query_type':'HTML','output':'<table></table>'},'Yes.'))
        self.assertEqual(result['score'],0)
        self.assertEqual(result['error_kind'],'invalid_prediction')

    def test_full_scope_requires_non_qa_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run = root/'run'; (run/'samples').mkdir(parents=True)
            gold = [dict(item_id='a', task_type='TQA', answer_list=['42'], image_id='im'),
                    dict(item_id='b', task_type='TFV', answer_list=['true'], image_id='im')]
            ann = root/'ann.json'; ann.write_text(json.dumps(gold))
            (root/'MMTab-eval_test_tables_23K.json').write_text('[]')
            mf = dict(config=dict(data_root=str(root), annotation='ann.json', protocol=score.OFFICIAL_PROTOCOL),
                      mode='full', annotation_sha256=score.sha(ann.read_bytes()),
                      coverage=score.official_coverage(gold),
                      rows=[dict(id='a', task_type='TQA', dataset_name='WTQ')])
            path = run/'manifest.json'; path.write_text(json.dumps(mf))
            (run/'samples'/(score.sha(b'a')+'.json')).write_text(json.dumps(
                dict(id='a', status='ok', answer='42')))
            with patch.object(sys, 'argv', ['score.py', '--run', str(run)]):
                with self.assertRaisesRegex(ValueError, 'declared scope'):
                    score.main()
                mf['rows'].append(dict(id='b', task_type='TFV', dataset_name='TabFact'))
                path.write_text(json.dumps(mf))
                with self.assertRaisesRegex(ValueError, 'Incomplete run'):
                    score.main()
                (run/'samples'/(score.sha(b'b')+'.json')).write_text(json.dumps(
                    dict(id='b', status='ok', answer='true')))
                score.main()
                report = (run/'metrics_normalized_repaired/METRICS.md').read_text(encoding='utf-8')
                self.assertIn('All MMTab-eval tasks', report)
                metrics = json.loads((run/'metrics_normalized_repaired/metrics.json').read_text())
                self.assertEqual(len(metrics['groups']), 2)
                self.assertEqual(metrics['provenance']['coverage']['unmapped_tasks'], {})

    def test_teds_format_denominators(self):
        kinds={'a':'HTML','b':'HTML','c':'Markdown','d':'Latex'}
        gold={k:{'original_query_type':'table recognition with '+v} for k,v in kinds.items()}
        results={k:{'score':1.,'error':None} for k in kinds}
        results['b']={'score':0.,'error':'No HTML table'}
        metrics, groups=score.aggregate_teds([{'question_id':k} for k in kinds],gold,results)
        self.assertEqual(metrics,{'HTML_TEDS':0.5,'Markdown_TEDS':1.,'LaTeX_TEDS':1.})
        self.assertEqual(groups['HTML']['n'],2)
        self.assertEqual(groups['HTML']['parse_or_compute_errors'],1)

    def test_source_hash_accepts_line_endings_rejects_edits(self):
        original=(score.OFFICIAL/'MMTab_evaluation.ipynb').read_bytes().replace(b'\r\n',b'\n')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=root/'MMTab_evaluation.ipynb'
            with patch.object(score,'OFFICIAL',root):
                try:
                    for content in (original, original.replace(b'\n',b'\r\n')):
                        p.write_bytes(content);score.functions.cache_clear()
                        self.assertIn('evaluate_mcd_questions',score.functions())
                    p.write_bytes(original+b' ');score.functions.cache_clear()
                    with self.assertRaisesRegex(ValueError,'hash changed'):
                        score.functions()
                finally:
                    score.functions.cache_clear()

    def test_qa_failure_keeps_denominator(self):
        gold={str(i):{'item_id':str(i),'answer_list':['42']} for i in range(2)}
        result=score.official_group('TQA','WTQ',[
            {'question_id':'0','text':'{"answer": ["42"]}'},
            {'question_id':'1','text':''}],gold,{})
        self.assertIsNone(result['scoring_error'])
        self.assertEqual(result['metrics']['Accuracy'],0.5)

    def test_teds_exact_and_empty(self):
        item={'original_query_type':'table recognition with HTML',
              'output':'<table><tr><td>42</td></tr></table>'}
        _,good=score.teds_one(('a',item,item['output']))
        _,empty=score.teds_one(('b',item,''))
        self.assertEqual(good['score'],1.0)
        self.assertEqual(empty['score'],0.0)

    def test_manifest_and_complete_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'data';data.mkdir();run=root/'run';(run/'samples').mkdir(parents=True)
            gold=[{'item_id':'a','answer_list':['42'],'image_id':'image'}]
            ann=data/'ann.json';ann.write_text(json.dumps(gold))
            (data/'MMTab-eval_test_tables_23K.json').write_text('[]')
            manifest={'config':{'data_root':str(data),'annotation':'ann.json'},
                      'mode':'full','annotation_sha256':score.sha(ann.read_bytes()),
                      'rows':[{'id':'a','task_type':'TQA','dataset_name':'WTQ'}]}
            (run/'manifest.json').write_text(json.dumps(manifest))
            args=['score.py','--run',str(run)]
            with patch.object(sys,'argv',args):
                with self.assertRaisesRegex(ValueError,'Incomplete'):
                    score.main()
                (run/'samples'/(score.sha(b'a')+'.json')).write_text(json.dumps({
                    'id':'a','status':'ok','answer':'{"answer": ["42"]}','finish_reason':'length'}))
                score.main()
            result=json.loads((run/'metrics_normalized_repaired/metrics.json').read_text())
            self.assertTrue(result['complete'])
            self.assertEqual(result['groups'][0]['metrics']['Accuracy'],1.0)
            self.assertEqual(result['groups'][0]['truncated'],1)


if __name__=='__main__':unittest.main()
