import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import evaluate as e
import shutil, sys, types

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);p=self.root/'x.png';p.write_bytes(b'image')
        self.row={'id':'one','image':str(p),'image_sha256':e.digest(b'image'),'question':'original question','original_query':'original question','task_type':'TQA','dataset_name':'WTQ'}
        self.cfg=json.loads((e.ROOT/'config.json').read_text())
    def raw(self):
        return io.BytesIO(json.dumps({'choices':[{'message':{'content':'42'},'finish_reason':'stop'}],'usage':{'total_tokens':9}}).encode())
    def test_opaque_image_ids(self):
        from data import prepare
        images=self.root/'images';images.mkdir()
        names=['TabFact_2-15621965-11.html.csv', 'ordinary', 'explicit.png']
        rows=[]
        for i,name in enumerate(names):
            filename=name if name.endswith('.png') else name+'.png'
            (images/filename).write_bytes(b'image')
            rows.append({'item_id':str(i),'image_id':name,'input':'question','task_type':'TFV','dataset_name':'TabFact'})
        (self.root/'ann.json').write_text(json.dumps(rows))
        selected,_=prepare({'data_root':str(self.root),'annotation':'ann.json'},'full',4)
        self.assertEqual(len(selected),3)
        self.assertTrue(selected[0]['image'].endswith('.html.csv.png'))
        (images/'duplicate').mkdir()
        (images/'duplicate'/'ordinary.png').write_bytes(b'image')
        with self.assertRaisesRegex(ValueError,'found 2'):
            prepare({'data_root':str(self.root),'annotation':'ann.json'},'full',4)

    def test_header_error_does_not_leak_key(self):
        key='prefix\rsecret'
        with patch.object(e.urllib.request,'urlopen',side_effect=ValueError("Invalid header value " + repr(key))):
            result=e.infer(self.row,self.cfg,key,e.Gate())
        self.assertNotIn('secret',json.dumps(result))
        self.assertNotIn('prefix',json.dumps(result))
        self.assertEqual(result['status'],'error')

    def test_request_parity(self):
        b=e.body_for(self.row,self.cfg)
        self.assertEqual(b['reasoning_effort'],'high');self.assertEqual(b['max_tokens'],8192)
        self.assertEqual(b['messages'][0]['content'][1]['text'],'original question')
        self.assertNotIn('temperature',b);self.assertNotIn('seed',b)
    def test_rate_limit_then_success(self):
        error=urllib.error.HTTPError('url',429,'limited',{'Retry-After':'0'},None)
        with patch.object(e.urllib.request,'urlopen',side_effect=[error,self.raw()]):
            result=e.infer(self.row,self.cfg,'secret',e.Gate())
        self.assertEqual(result['status'],'ok');self.assertEqual(len(result['attempts']),2)
    def test_400_continues_and_redacts(self):
        gate=e.Gate()
        body=json.dumps({'error':{'code':'bad_image','message':'Invalid image secret-token-123'}}).encode()
        error=urllib.error.HTTPError('url',400,'bad',{},io.BytesIO(body))
        with patch.object(e.urllib.request,'urlopen',side_effect=[error,self.raw()]):
            failed=e.infer(self.row,self.cfg,'secret-token-123',gate)
            success=e.infer(self.row,self.cfg,'secret-token-123',gate)
        self.assertFalse(gate.stop.is_set())
        self.assertEqual(failed['error_category'],'sample_request_rejected')
        self.assertEqual(failed['service_error']['code'],'bad_image')
        self.assertNotIn('secret-token-123',json.dumps(failed))
        self.assertEqual(success['status'],'ok')

    def test_non_json_error_body_is_not_saved(self):
        error=urllib.error.HTTPError('url',400,'bad',{},io.BytesIO(b'<html>private</html>'))
        self.assertEqual(e.safe_service_error(error,'key'),{})

    def test_fatal_stops_batch(self):
        gate=e.Gate()
        with patch.object(e.urllib.request,'urlopen',side_effect=urllib.error.HTTPError('url',401,'secret',{},None)):
            result=e.infer(self.row,self.cfg,'secret',gate)
        self.assertTrue(gate.stop.is_set());self.assertNotIn('secret',str(result))
    def test_resume_and_concurrency_change(self):
        (self.root/'config.json').write_text(json.dumps(self.cfg))
        for name in ('data.py','gls_core.py','normalization.py'):
            shutil.copy2(e.ROOT/name,self.root/name)
        shutil.copytree(e.ROOT/'official',self.root/'official')
        args=['evaluate.py','full','--config',str(self.root/'config.json')]
        # Windows test host: mock only the Linux locking primitive.
        lock_module=types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None)
        with patch.dict(sys.modules,{'fcntl':lock_module}),patch.object(e,'ROOT',self.root),patch.object(e,'prepare',return_value=([self.row],'hash')),patch.dict(e.os.environ,{'ZHIPU_API_KEY':'secret'}):
            with patch('sys.argv',args),patch.object(e.urllib.request,'urlopen',side_effect=lambda *a,**kw:self.raw()) as api:
                self.assertEqual(e.main(),0);self.assertEqual(api.call_count,3)
            mf=self.root/'outputs/full/manifest.json'
            previous=mf.read_text()
            with patch('sys.argv',args+['--concurrency','30']),patch.object(e.urllib.request,'urlopen') as api:
                self.assertEqual(e.main(),0);api.assert_not_called()
            self.assertEqual(mf.read_text(),previous)
            self.assertNotIn('secret',previous)
    def test_empty_response_is_error(self):
        raw=io.BytesIO(b'{"choices":[{"message":{"content":""},"finish_reason":"length"}]}')
        with patch.object(e.urllib.request,'urlopen',return_value=raw):r=e.infer(self.row,self.cfg,'secret',e.Gate())
        self.assertEqual(r['status'],'error');self.assertEqual(r['finish_reason'],'length')
        self.assertEqual(r['error_category'],'output_limit_empty')

if __name__=='__main__':unittest.main()
