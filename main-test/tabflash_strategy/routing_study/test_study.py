"""CPU-only validation. No model output is simulated for the research comparison."""
import sys
import tempfile
import unittest
from pathlib import Path
import run as r

sys.path.insert(0,str(r.ROOT/'frozen/v20'))

class Tests(unittest.TestCase):
    def test_equivalent_plans_and_duties(self):
        for ex in r.EXAMPLES:
            self.assertEqual(r.parse(r.example('tagged',ex),'tagged'),r.parse(r.example('json',ex),'json'))
        for fmt in ('tagged','json'):
            self.assertTrue(r.prompt(fmt+'_examples').startswith(r.prompt(fmt+'_plain')+'\nExamples'))
        for text,fmt in [('The answer is 42','tagged'),('{"answer":42}','json'),('ROUTE: none\nREASON: clear','json')]:
            with self.assertRaises(ValueError): r.parse(text,fmt)

    def test_resume_after_interruption(self):
        body={'messages':[{'role':'system','content':'original'},{'role':'user','content':'same question and image'}],'max_tokens':4096}
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);seen=[]
            def reply(b):
                seen.append(b['messages'][0]['content'])
                self.assertEqual(b['messages'][1],body['messages'][1])
                self.assertEqual(b['max_tokens'],4096)
                if len(seen)==2: raise RuntimeError('interrupted')
                text='42' if len(seen)==1 else r.example('tagged',r.EXAMPLES[0])
                return {'choices':[{'message':{'content':text},'finish_reason':'stop'}]}
            job=('sample','TCE','tagged_plain',body)
            with self.assertRaises(RuntimeError): r.run_job(job,out,reply)
            r.run_job(job,out,reply);r.run_job(job,out,reply)
            self.assertEqual(len(seen),3)
            result=r.read(out/'results/tagged_plain/sample.json')
            self.assertEqual(len(result['attempts']),2);self.assertEqual(result['plan']['optional_roles'],[])
            self.assertEqual(body['messages'][0]['content'],'original')

if __name__=='__main__': unittest.main()
