"""Ranking semantics, frozen nineteen-negative evidence, and resume identity."""

from pathlib import Path
import json
import math
import tempfile
import unittest
from evaluation.metrics import METRIC_KEYS, metrics, metrics_per_user, read_rows
from training.prepare_data import digest, validate_resume_manifest, verify_dataset

ROOT = Path(__file__).resolve().parents[1]


class MetricTests(unittest.TestCase):
    def test_ties_share_rank_credit(self):
        row = dict(source_dataset="s", user_key="u")
        vector = metrics_per_user([row], [[1] * 20])[("s", "u")]
        result = dict(zip(METRIC_KEYS, vector))
        self.assertAlmostEqual(result["pairwise_accuracy"], 0.5)
        self.assertAlmostEqual(result["hr_at_1"], 1 / 20)
        self.assertAlmostEqual(
            result["ndcg_at_5"], sum(1 / math.log2(k + 1) for k in range(1, 6)) / 20
        )

    def test_sources_have_equal_weight(self):
        rows = [dict(source_dataset="large", user_key=str(i)) for i in range(9)]
        rows.append(dict(source_dataset="small", user_key="only"))
        result = metrics(rows, [[1] + [0] * 19] * 9 + [[0] + [1] * 19])
        self.assertAlmostEqual(result["hr_at_1"], 0.5)
        self.assertEqual(result["users"], 10)

    def test_frozen_nineteen_negative_results(self):
        expected = dict(
            full=0.7994054649938658, no_history=0.7849065401009958, no_profile=0.673501320161184
        )
        for group, value in expected.items():
            path = ROOT / "reports/current/cache" / f"{group}-full.json"
            if not path.exists():
                self.skipTest("Server prediction artifacts are not installed")
            data = (
                ROOT / "data/processed/preference"
                if group == "full"
                else ROOT / "data/processed/ablations" / group
            )
            saved = json.loads(path.read_text())
            rows = read_rows(data, "test")
            self.assertEqual(saved["context_ids"], [r["context_id"] for r in rows])
            result = metrics(rows, saved["scores"])
            self.assertEqual(result["candidate_counts"], [20])
            self.assertAlmostEqual(result["ndcg_at_5"], value, places=12)

    def test_twenty_candidate_boundaries(self):
        for rank in [1, 3, 4, 5, 6, 10, 11, 20]:
            result = metrics(
                [dict(source_dataset="s", user_key="u")],
                [[0] + [1] * (rank - 1) + [-1] * (20 - rank)],
            )
            for k in (1, 3, 5, 10):
                self.assertAlmostEqual(result[f"hr_at_{k}"], float(rank <= k))
                self.assertAlmostEqual(
                    result[f"ndcg_at_{k}"], 1 / math.log2(rank + 1) if rank <= k else 0
                )
            self.assertAlmostEqual(result["mrr_at_5"], 1 / rank if rank <= 5 else 0)
            self.assertEqual(result["ndcg_at_1"], result["hr_at_1"])

    def test_tie_crosses_cutoff(self):
        result = metrics(
            [dict(source_dataset="s", user_key="u")], [[1] + [2] * 3 + [1] * 3 + [0] * 13]
        )
        self.assertEqual(result["hr_at_5"], 0.5)
        self.assertAlmostEqual(result["ndcg_at_5"], (1 / math.log2(5) + 1 / math.log2(6)) / 4)

    def test_invalid_predictions_are_rejected(self):
        row = dict(source_dataset="s", user_key="u")
        with self.assertRaises(ValueError):
            metrics([row], [])
        with self.assertRaises(ValueError):
            metrics([row], [[float("nan")] + [0] * 19])


class DatasetIdentityTests(unittest.TestCase):
    def fixture(self, root):
        artifacts = {}
        for split in ("train", "validation", "test"):
            candidates = [
                dict(category=str(i), category_id=str(i), poi_id=str(i)) for i in range(20)
            ]
            row = dict(
                split=split,
                user_key="user-" + split,
                positive_candidate=candidates[0],
                negative_candidates=candidates[1:],
            )
            shard = root / f"source-{split}.jsonl"
            shard.write_text(json.dumps(row) + "\n")
            artifacts[shard.name] = digest(shard)
        manifest = dict(negatives_per_positive=19, artifacts=artifacts)
        (root / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    def test_other_candidate_counts_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self.fixture(root)
            self.assertEqual(verify_dataset(root)["contexts"], dict(train=1, validation=1, test=1))
            manifest["negatives_per_positive"] = 4
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                verify_dataset(root)

    def test_unlisted_shards_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            (root / "extra-train.jsonl").write_bytes((root / "source-train.jsonl").read_bytes())
            with self.assertRaises(ValueError):
                verify_dataset(root)

    def test_resume_accepts_only_metadata_migration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            original = self.fixture(data)
            saved = digest(data / "manifest.json")
            provenance = root / "run/provenance"
            provenance.mkdir(parents=True)
            (provenance / "dataset_manifest.json").write_bytes(
                (data / "manifest.json").read_bytes()
            )
            current = dict(original, description="Normalized metadata")
            (data / "manifest.json").write_text(json.dumps(current))
            with self.assertRaises(ValueError):
                validate_resume_manifest(data, root / "run/last", None)
            validate_resume_manifest(data, root / "run/last", saved)
            changed = dict(current, artifacts=dict(current["artifacts"]))
            changed["artifacts"]["source-train.jsonl"] = "0" * 64
            (data / "manifest.json").write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                validate_resume_manifest(data, root / "run/last", saved)
            with self.assertRaises(ValueError):
                validate_resume_manifest(data, root / "run/last", "0" * 64)


if __name__ == "__main__":
    unittest.main()
