import ast
import random
import unittest
import normalization as n
from score import functions

class WireTests(unittest.TestCase):
    def test_trailing_backslash(self):
        values = ['markup ' + chr(92), chr(92)*2, chr(92) + '"', '']
        self.check(values)

    def check(self, values):
        wire = n.qa_wire(values)
        self.assertEqual(ast.literal_eval(wire)['answer'], values)
        if all(values):
            self.assertEqual(functions()['extract_tqa_answer_list'](wire), values)

    def test_special_characters(self):
        self.check(['a"b', "it's", '[x]', '{answer: x}', chr(0),
                    'line\nnext', '中文', chr(0x1f600), r'\u0022'])

    def test_random_roundtrip(self):
        rng = random.Random(42)
        alphabet = list('abc []{}' + chr(34) + "'" + chr(92) + '\n\t') + ['中', chr(0x1f600)]
        for _ in range(1000):
            self.check([''.join(rng.choices(alphabet, k=rng.randrange(80)))])

if __name__ == '__main__':
    unittest.main()
