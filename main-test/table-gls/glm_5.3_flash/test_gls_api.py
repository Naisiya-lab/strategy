import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import evaluate as e
class Pipeline(unittest.TestCase):
 def test_stage_failure_resume_and_api_template(self):
  cfg=json.loads((e.ROOT/'config.json').read_text());calls=[]
  row=dict(id='a',task_type='TQA',dataset_name='WTQ',original_query='Which year?',question='Which year?',image='dummy',image_sha256='dummy')
  with tempfile.TemporaryDirectory() as d:
   out=Path(d)
   def first(sample,cfg,key,gate):
    calls.append(sample['question'])
    self.assertNotIn('<|im_start|>',sample['question'])
    if len(calls)==2:return dict(status='error',error='simulated timeout')
    return dict(status='ok',answer='{"target_rows":["2020"]}',finish_reason='stop',usage={})
   with patch.object(e,'infer',side_effect=first):result=e.infer_gls(row,cfg,'secret',e.Gate(),out)
   self.assertEqual(result['failed_stage'],2)
   calls.clear()
   def second(sample,cfg,key,gate):
    calls.append(sample['question'])
    self.assertEqual(cfg['max_tokens'],8192)
    answer='Sub-table: year 2020' if len(calls)==1 else 'Reasoning: visible. {"answer":["2020"]}'
    return dict(status='ok',answer=answer,finish_reason='stop',usage={'total_tokens':10})
   with patch.object(e,'infer',side_effect=second):result=e.infer_gls(row,cfg,'secret',e.Gate(),out)
   self.assertEqual(result['status'],'ok');self.assertEqual(len(calls),2)
   self.assertIn('2020',calls[0]);self.assertIn('year 2020',calls[1])
   with patch.object(e,'infer',side_effect=AssertionError('duplicate request')):e.infer_gls(row,cfg,'secret',e.Gate(),out)
   self.assertEqual(len(list((out/'stages').rglob('*.json'))),3)
   self.assertNotIn('secret',''.join(p.read_text() for p in out.rglob('*.json')))
if __name__=='__main__':unittest.main()
