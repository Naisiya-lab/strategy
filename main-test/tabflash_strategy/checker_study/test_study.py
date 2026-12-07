import json
import sys
import unittest
from pathlib import Path
import run as study

sys.path.insert(0,str(study.ROOT/'frozen/v20'))

class Tests(unittest.TestCase):
    def test_controls(self):
        cells=[dict(row_id='2',column_id='3',cell_value='A'),dict(row_id='1',column_id='4',cell_value='B')]
        q='row 1 and column 4, row 2 and column 3'
        for x in (json.dumps(cells), 'Cells: '+', '.join(map(str,cells))):
            self.assertEqual(study.controls(x,q),cells)
        self.assertIsNone(study.controls(cells[:-1],q))
        self.assertIsNone(study.controls(cells,q+', row 7 and column 9'))

    def test_factors(self):
        for arm in ['v20','v22']:
            original=(study.ROOT/'frozen'/arm/'tool_loop_runtime/prompts/adaptive/explicit_check.txt').read_text()
            groups=[study.prompt(original,g) for g in study.GROUPS]
            self.assertEqual(len(set(groups)),4)
            self.assertEqual(groups[0],original)
            for g,text in zip(study.GROUPS,groups):
                self.assertEqual(study.ITEMS in text,g.endswith('items'))
                self.assertEqual(study.SHORT in text,g.startswith('short'))

    def test_scoring(self):
        v={'status':'passed','items':[dict(target='r1c1',candidate=None,observed='a',location='r1c1',judgment='missing')]}
        r=study.evaluate(json.dumps(v),'short_items',2)
        self.assertEqual(r['verdict'],'passed')
        self.assertEqual(len(r['flags']),2)
        s=study.summarize([dict(r,group='short_items',kind='omission')])
        self.assertEqual(s['short_items']['omission']['count'],1)
        self.assertEqual(study.evaluate('{"status":"passed","status":"uncertain"}','long_old')['verdict'],'invalid')
        self.assertEqual(study.evaluate('{"status":"passed","issues":[],"checked_facts":["r1c1 contains a as claimed"]}','long_old')['verdict'],'passed')

if __name__=='__main__': unittest.main()
