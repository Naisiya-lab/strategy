"""CPU contract tests for the native task mapping and no-answer-leakage boundary."""
import json
from pathlib import Path
import tempfile
import unittest
from data import prepare, official_coverage, official_question


class OfficialProtocolTests(unittest.TestCase):
    def test_choices_preserved_without_json_instructions(self):
        row = dict(item_id='q', dataset_name='TabMCQ', original_query='Which?',
                   input='Return JSON.\nWhich?\n1. a\n2. b\n3. c\n4. d', output='b')
        self.assertEqual(official_question(row), 'Which?\n1. a\n2. b\n3. c\n4. d')
        row['input'] = 'Which? missing options'
        with self.assertRaises(ValueError):
            official_question(row)

    def test_original_question_and_unsupported_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'images').mkdir()
            (root / 'images/q.png').write_bytes(b'fixture')
            rows = [dict(item_id='q', image_id='q', task_type='TQA', dataset_name='WTQ',
                         input='INJECTED JSON INSTRUCTION', original_query='Which year?',
                         output='SECRET GOLD', answer_list=['SECRET GOLD']),
                    dict(item_id='s', image_id='absent', task_type='TSD', dataset_name='TSD')]
            (root / 'ann.json').write_text(json.dumps(rows))
            cfg = dict(data_root=tmp, annotation='ann.json', seed=42, protocol='official-v1')
            prepared, _ = prepare(cfg, 'full', 4)
            self.assertEqual(len(prepared), 1)
            self.assertEqual(prepared[0]['question'], 'Which year?')
            self.assertEqual(prepared[0]['official_task'], 'Table_VQA')
            self.assertNotIn('SECRET', json.dumps(prepared))
            self.assertNotIn('INJECTED', json.dumps(prepared))
            self.assertEqual(official_coverage(rows)['unmapped_tasks'], {'TSD': 1})
            rows[0].pop('original_query')
            (root / 'ann.json').write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, 'Missing original_query'):
                prepare(cfg, 'full', 4)


if __name__ == '__main__':
    unittest.main()
