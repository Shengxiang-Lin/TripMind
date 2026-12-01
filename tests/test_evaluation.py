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

class TopKTests(unittest.TestCase):
    def result(self, values):
        return metrics([dict(source_dataset='s', user_key='u')], [values])

    def test_topk_boundaries(self):
        for rank in range(1, 6):
            # Distinct negative scores put the positive at the requested rank.
            values = [0.] + [1.]* (rank-1) + [-1.]*(5-rank)
            result = self.result(values)
            for k in (1, 3, 5):
                self.assertAlmostEqual(result[f'hr_at_{k}'], float(rank <= k))
                self.assertAlmostEqual(result[f'ndcg_at_{k}'], 1/math.log2(rank+1) if rank <= k else 0.)
            self.assertAlmostEqual(result['mrr_at_5'], 1/rank)
            self.assertAlmostEqual(result['ndcg'], result['ndcg_at_5'])
            self.assertAlmostEqual(result['hit_at_1'], result['hr_at_1'])

    def test_tie_crosses_cutoff(self):
        result = self.result([2,3,2,2,0])  # positive uniformly occupies ranks 2,3,4
        self.assertAlmostEqual(result['hr_at_3'], 2/3)
        self.assertAlmostEqual(result['ndcg_at_3'], (1/math.log2(3)+1/math.log2(4))/3)
        self.assertEqual(result['ndcg_at_1'], 0.)

    def test_all_tied_and_redundant_metrics(self):
        result = self.result([1]*5)
        self.assertAlmostEqual(result['hr_at_3'], .6)
        self.assertEqual(result['hr_at_5'], 1.)
        self.assertAlmostEqual(result['hr_at_1'], result['ndcg_at_1'])
        self.assertAlmostEqual(result['ndcg_at_3'], sum(1/math.log2(r+1) for r in (1,2,3))/5)

    def test_twenty_candidate_boundaries_and_ties(self):
        for rank in [1,3,4,5,6,10,11,20]:
            result = self.result([0.]+[1.]*(rank-1)+[-1.]*(20-rank))
            for k in [1,3,5,10]:
                self.assertAlmostEqual(result[f'hr_at_{k}'], float(rank<=k))
                self.assertAlmostEqual(result[f'ndcg_at_{k}'], 1/math.log2(rank+1) if rank<=k else 0.)
            self.assertAlmostEqual(result['mrr_at_5'], 1/rank if rank<=5 else 0.)
        result=self.result([1]+[2]*3+[1]*3+[0]*13)
        self.assertEqual(result['hr_at_5'], .5)
        self.assertAlmostEqual(result['ndcg_at_5'], (1/math.log2(5)+1/math.log2(6))/4)

    def test_invalid_predictions_are_rejected(self):
        with self.assertRaises(ValueError):metrics([dict(source_dataset='s',user_key='u')], [])
        with self.assertRaises(ValueError):self.result([float('nan'),0,0,0,0])

if __name__ == '__main__': unittest.main()
