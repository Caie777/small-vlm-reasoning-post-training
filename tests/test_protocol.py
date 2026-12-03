import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'multimodal_experiment_v2'
sys.path.insert(0, str(CODE))
from freeze_data import plan_digest
from image_baseline import chart_score, ref_score


class ProtocolTests(unittest.TestCase):
    def test_score_boundaries(self):
        self.assertTrue(chart_score('105', ['100'], 'count')['correct'])
        self.assertFalse(chart_score('106', ['100'], 'count')['correct'])
        self.assertFalse(chart_score('0.001', ['0'], 'count')['correct'])
        formatted = chart_score('Answer: 10', ['10'], 'count')
        self.assertFalse(formatted['correct'])
        self.assertTrue(formatted['recoverable_correct'])
        self.assertTrue(ref_score('[0,0,50,100]', [0,0,100,100])['correct'])
        self.assertFalse(ref_score('[0,0,49,100]', [0,0,100,100])['correct'])
        self.assertFalse(ref_score('box: [0,0,100,100]', [0,0,100,100])['correct'])

    def test_selection_seal(self):
        seal = json.loads((CODE / 'sample_plan_seal.json').read_text())
        for key in ('sha256', 'images_sha256'):
            self.assertRegex(seal[key], r'^[a-f0-9]{64}$')
        for rows in seal['rows'].values():
            self.assertEqual(len(set(rows)), 64)
        self.assertFalse(set(seal['rows']['chart']) & {2, 4})
        self.assertEqual(plan_digest({'a': 0, 'b': 1}), plan_digest({'b': 1, 'a': 0}))
        self.assertNotEqual(plan_digest([1, 2]), plan_digest([2, 1]))
