import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0, str(Path(__file__).parent/'runtime'))
import tabflash_fallback as f

class FallbackTests(unittest.TestCase):
    def test_context_is_opt_in(self):
        before = f.StrategyTask.run, f.stages.decode_with_audit
        with f.enabled():
            self.assertNotEqual(before, (f.StrategyTask.run, f.stages.decode_with_audit))
        self.assertEqual(before, (f.StrategyTask.run, f.stages.decode_with_audit))

    def test_wire_repair(self):
        import json
        def reader(t, interface):
            try: return json.loads(t), []
            except ValueError as e: raise f.ProtocolError([str(e)])
        text = '{"html":"a\nb"}'
        self.assertEqual(f.decode(reader,text,'adaptive_understand')[0]['html'], 'a\nb')
        for value, role in [(text[:-1],'adaptive_understand'),(text,'adaptive_check')]:
            with self.assertRaises(f.ProtocolError): f.decode(reader,value,role)

    def test_checker(self):
        with tempfile.TemporaryDirectory() as d:
            t = Mock(folder=Path(d), cfg={'strategy_controller':{'maintain':True}})
            t.state = dict(phase='check', active_call=dict(role='check',stage='s'),
                           candidate_ref='r',candidate=dict(answer='42'),history=[])
            t.validate.return_value = ({},{'delivery':{'errors':[]}})
            f.transport.save_json(t.folder/'s.json',{'protocol':{'errors':['bad'],'status':'exhausted'}})
            original = Mock(side_effect=f.ProtocolError(['bad'],'check','s'))
            t.finish.side_effect = lambda *a: (a,t.cfg['strategy_controller']['maintain'])
            self.assertEqual(f.run_task(original,t),(('checker_format_exhausted','unverified'),False))
            self.assertTrue(t.cfg['strategy_controller']['maintain'])
            t.validate.return_value = ({},{'delivery':{'errors':['invalid']}})
            with self.assertRaises(f.ProtocolError): f.run_task(original,t)
            t.ev.get.side_effect = ValueError('obsolete')
            with self.assertRaises(f.ProtocolError): f.run_task(original,t)
            with self.assertRaises(ConnectionError): f.run_task(Mock(side_effect=ConnectionError()),t)
            self.assertEqual(t.finish.call_count,1)
