"""Guard metric semantics and reproduce the retained reference predictions."""
from pathlib import Path
import json
import math
import unittest
import numpy as np
from evaluation.metrics import metrics, metrics_per_user, read_rows

ROOT = Path(__file__).resolve().parents[1]

class MetricTests(unittest.TestCase):
    def test_ties_share_rank_credit(self):
        rows = [dict(source_dataset='s', user_key='u')]
        result = metrics_per_user(rows, [[1,1,1,1,1]])[('s','u')]
        self.assertAlmostEqual(result[0], .5)
        self.assertAlmostEqual(result[1], .2)
        self.assertAlmostEqual(result[2], np.mean([1/math.log2(k+1) for k in range(1,6)]))

    def test_sources_have_equal_weight(self):
        rows = [dict(source_dataset='large', user_key=str(i)) for i in range(9)]
        rows.append(dict(source_dataset='small', user_key='only'))
        scores = [[1,0,0,0,0]]*9 + [[0,1,1,1,1]]
        result = metrics(rows, scores)
        self.assertAlmostEqual(result['hit_at_1'], .5)
        self.assertEqual(result['users'], 10)

    def test_retained_reference_metrics(self):
        rows = read_rows(ROOT/'data/processed/preference', 'test')
        saved = json.loads((ROOT/'reports/reference/predictions.json').read_text())
        report = json.loads((ROOT/'reports/reference/comparison.json').read_text())
        scores = saved['scores']
        for view in ['full','no_history','shuffled_history']:
            actual = metrics(rows, scores[view]); expected = report['metrics']['v3_'+view]
            for metric in ['pairwise_accuracy','hit_at_1','ndcg']:
                self.assertAlmostEqual(actual[metric], expected[metric], places=12)

if __name__ == '__main__': unittest.main()
