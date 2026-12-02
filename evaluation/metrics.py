"""Tie-aware sampled ranking metrics with equal-source, user-macro aggregation."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np

CUTOFFS = (1, 3, 5, 10)
METRIC_KEYS = [
    "pairwise_accuracy",
    *[f"hr_at_{k}" for k in CUTOFFS],
    *[f"ndcg_at_{k}" for k in CUTOFFS],
    "mrr_at_5",
]


def read_rows(root, split):
    rows = []
    for path in sorted(Path(root).glob(f"*-{split}.jsonl")):
        with path.open() as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def shuffled_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_dataset"]].append(row)
    result = []
    for row in rows:
        donors = [r for r in groups[row["source_dataset"]] if r["user_key"] != row["user_key"]]
        if not donors:
            raise ValueError("History shuffling requires at least two users per source")
        # Frozen corruption salt preserves the existing published inference ablation.
        index = int(
            hashlib.sha256(("shuffle-v2" + row["context_id"]).encode()).hexdigest()[:16], 16
        ) % len(donors)
        result.append(dict(row, history_categories=donors[index]["history_categories"]))
    return result


def metrics_per_user(rows, scores):
    if not rows or len(rows) != len(scores):
        raise ValueError("Rows and scores must have equal nonzero lengths")
    users = defaultdict(list)
    for row, values in zip(rows, scores):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
            raise ValueError("Expected a finite positive/negative score vector")
        greater = int(np.sum(values[1:] > values[0]))
        tied = 1 + int(np.sum(values[1:] == values[0]))
        ranks = np.arange(greater + 1, greater + tied + 1, dtype=float)
        pairwise = (np.sum(values[1:] < values[0]) + 0.5 * (tied - 1)) / (len(values) - 1)
        hits = [float(np.mean(ranks <= k)) for k in CUTOFFS]
        ndcg = [float(np.mean(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0.0))) for k in CUTOFFS]
        mrr = float(np.mean(np.where(ranks <= 5, 1 / ranks, 0.0)))
        users[(row["source_dataset"], row["user_key"])].append([pairwise, *hits, *ndcg, mrr])
    return {user: np.mean(values, axis=0) for user, values in users.items()}


def metrics(rows, scores):
    users = metrics_per_user(rows, scores)
    groups = defaultdict(list)
    for (source, _), values in users.items():
        groups[source].append(values)
    means = {source: np.mean(values, axis=0) for source, values in groups.items()}
    overall = np.mean(list(means.values()), axis=0)
    return dict(
        contexts=len(rows),
        users=len(users),
        candidate_counts=sorted({len(v) for v in scores}),
        positive_candidates=1,
        ranking_scope="sampled_category_candidates",
        **dict(zip(METRIC_KEYS, map(float, overall))),
        per_source={
            source: dict(users=len(groups[source]), **dict(zip(METRIC_KEYS, map(float, values))))
            for source, values in means.items()
        },
    )


def difference(rows, full, other):
    a, b = metrics_per_user(rows, full), metrics_per_user(rows, other)
    groups = defaultdict(list)
    for (source, user), values in a.items():
        groups[source].append(values - b[(source, user)])
    arrays = [np.asarray(values) for values in groups.values()]
    rng = np.random.default_rng(20261130)
    samples = np.asarray(
        [
            np.mean([v[rng.integers(0, len(v), len(v))].mean(axis=0) for v in arrays], axis=0)
            for _ in range(5000)
        ]
    )
    points = np.mean([v.mean(axis=0) for v in arrays], axis=0)
    return {
        name: dict(
            delta=float(points[i]),
            ci95=[
                float(np.quantile(samples[:, i], 0.025)),
                float(np.quantile(samples[:, i], 0.975)),
            ],
        )
        for i, name in enumerate(METRIC_KEYS)
    }


def checkpoint_digest(checkpoint):
    checkpoint = Path(checkpoint)
    digest = hashlib.sha256()
    files = [
        checkpoint / "score_head.safetensors",
        *(checkpoint / "backbone").rglob("*.safetensors"),
        *(checkpoint / "backbone").glob("*.json"),
    ]
    for file in sorted(files):
        digest.update(str(file.relative_to(checkpoint)).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()
