import ast, unittest, random
import normalization as n
import score
class Wire(unittest.TestCase):
 def test_unicode_and_escape_roundtrip(self):
  values=['plain','a"b',"a'b",'[brackets]',chr(92)+'"',chr(92)+'[',chr(0x1f600),chr(0x20000),'line\nnext']
  rng=random.Random(42)
  values += [''.join(chr(rng.randrange(0x110000)) for _ in range(12)) for _ in range(1000)]
  for v in values:self.assertEqual(ast.literal_eval(n.qa_wire([v]))['answer'],[v])
 def test_official_parser(self):
  v=chr(0x1f600)+chr(92)+'"[x]'
  gold={'x':{'dataset_name':'WTQ','answer_list':[v]}}
  result=score.official_group('TQA','WTQ',[{'question_id':'x','text':n.qa_wire([v])}],gold,{})
  self.assertIsNone(result['scoring_error'])
  self.assertTrue(any(x==1 for x in result['metrics'].values()),result)
if __name__=='__main__':unittest.main()
