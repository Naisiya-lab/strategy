"""CPU tests for full MMTab routing and the no-reference-input boundary."""
import json
from pathlib import Path
import tempfile
import unittest
from data import prepare, official_coverage, official_question, OFFICIAL_PROTOCOL


class OfficialProtocolTests(unittest.TestCase):
    def test_input_preserved_verbatim(self):
        row = dict(item_id='q', input='  Title: T\nUnit: kg\nReturn JSON.\nWhich?\n1. a\n2. b  ',
                   original_query='Which?', output='SECRET GOLD')
        self.assertEqual(official_question(row), row['input'])
        row.pop('input')
        with self.assertRaisesRegex(ValueError, 'Missing input'):
            official_question(row)

    def test_all_tasks_are_retained_without_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'images').mkdir()
            (root / 'images/q.png').write_bytes(b'fixture')
            tasks = ['TQA', 'TFV', 'T2T', 'TSD', 'TCE', 'TCL', 'MCD', 'RCE', 'TR',
                     'OOD_TSD', 'OOD_TCE', 'OOD_TCL', 'OOD_RCE']
            rows = [dict(item_id=t, image_id='q', task_type=t, dataset_name=t,
                         input='Instruction ' + t + ': return JSON.', original_query='unused',
                         output='SECRET GOLD', answer_list=['SECRET GOLD']) for t in tasks]
            (root / 'ann.json').write_text(json.dumps(rows))
            cfg = dict(data_root=tmp, annotation='ann.json', seed=42, protocol=OFFICIAL_PROTOCOL)
            for mode in ['full', 'smoke']:
                prepared, _ = prepare(cfg, mode, 4)
                self.assertEqual({r['task_type'] for r in prepared}, set(tasks))
                by_id = {r['item_id']: r for r in rows}
                for item in prepared:
                    self.assertEqual(item['question'], by_id[item['id']]['input'])
                    self.assertEqual(item['official_task'], 'Table_VQA')
                    self.assertEqual(item['question_source'], 'input')
                self.assertNotIn('SECRET GOLD', json.dumps(prepared))
                self.assertNotIn('unused', json.dumps(prepared))
            coverage = official_coverage(rows)
            self.assertEqual(coverage['eligible_samples'], len(rows))
            self.assertEqual(coverage['unmapped_tasks'], {})


if __name__ == '__main__':
    unittest.main()
