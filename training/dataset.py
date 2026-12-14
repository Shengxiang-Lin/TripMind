"""Deterministic source-balanced sampling, prompt pairs and collation."""
from __future__ import annotations

import json
import random
from itertools import islice, zip_longest
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.utils.data import IterableDataset, get_worker_info

from tripmind.preference_prompt import build_record_prompt
from tripmind.processing.common import stable_id


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def data_files(root: Path, split: str) -> list[Path]:
    paths = sorted(root.glob(f"*-{split}.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No *-{split}.jsonl files found under {root}")
    return paths


def count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(bool(line.strip()) for line in stream)


def iter_sampled(path: Path, quota: int, seed: int) -> Iterable[dict[str, Any]]:
    """Systematic sample with one reproducible random offset in the first stride."""
    if quota <= 0:
        raise ValueError("Per-source quota must be positive")
    total = count_lines(path)
    if quota >= total:
        yield from iter_jsonl(path)
        return
    # Integer form of floor(offset + sample * total / quota).
    offset = random.Random(seed).randrange(total)
    targets = ((offset + sample * total) // quota for sample in range(quota))
    target = next(targets)
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(line for line in stream if line.strip()):
            if index == target:
                yield json.loads(line)
                target = next(targets, None)
                if target is None:
                    return


def source_name(path: Path) -> str:
    return path.stem.rsplit("-", 1)[0]


def source_counts(
    paths: list[Path],
    limit: int | None,
    quota: int | None,
) -> dict[str, int]:
    counts = {}
    remaining = limit
    for path in paths:
        if quota is not None:
            count = min(quota, count_lines(path))
        elif remaining is None:
            count = count_lines(path)
        else:
            with path.open(encoding="utf-8") as stream:
                count = sum(1 for _ in islice((line for line in stream if line.strip()), remaining))
            remaining -= count
        counts[source_name(path)] = count
    return counts


def source_seed(seed: int, path: Path) -> int:
    return int(stable_id("genup_source_sample", seed, path.name)[:16], 16)


def _drop_history(context_id: str, negative_id: str, fraction: float, seed: int) -> bool:
    if fraction <= 0:
        return False
    value = int(stable_id("history_dropout", seed, context_id, negative_id)[:12], 16) / 16**12
    return value < fraction


class PairwiseJsonlDataset(IterableDataset):
    def __init__(
        self,
        paths: list[Path],
        *,
        history_dropout: float,
        history_char_limit: int,
        seed: int,
        shuffle_buffer: int,
        max_contexts: int | None,
        max_contexts_per_source: int | None = None,
        profile_dropout: float = 0.0,
        history_format: str = "sequence",
    ):
        super().__init__()
        self.paths = paths
        self.history_dropout = history_dropout
        self.profile_dropout = profile_dropout
        self.history_format = history_format
        self.history_char_limit = history_char_limit
        self.seed = seed
        self.shuffle_buffer = max(1, shuffle_buffer)
        self.max_contexts = max_contexts
        if max_contexts is not None and max_contexts_per_source is not None:
            raise ValueError("Cannot combine global and per-source training limits")
        self.max_contexts_per_source = max_contexts_per_source
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _records(self) -> Iterable[dict[str, Any]]:
        paths = list(self.paths)
        random.Random(self.seed + self.epoch).shuffle(paths)
        if self.max_contexts_per_source is None:
            records = (record for path in paths for record in iter_jsonl(path))
            yield from islice(records, self.max_contexts)
            return
        samples = [
            iter_sampled(
                path, self.max_contexts_per_source, source_seed(self.seed + self.epoch, path)
            )
            for path in paths
        ]
        # Stream one sample from each source before feeding the existing pair shuffle.
        for group in zip_longest(*samples):
            yield from (record for record in group if record is not None)

    def _pairs(self) -> Iterable[dict[str, str]]:
        worker = get_worker_info()
        num_workers = worker.num_workers if worker else 1
        worker_id = worker.id if worker else 0
        pairs = (
            (record, negative)
            for record in self._records()
            for negative in record["negative_candidates"]
        )
        for pair_index, (record, negative) in enumerate(pairs):
            if pair_index % num_workers != worker_id:
                continue
            common = {
                "history_format": self.history_format,
                "no_profile": _drop_history(
                    str(record["context_id"]),
                    str(negative.get("poi_id", "")),
                    self.profile_dropout,
                    self.seed + 17,
                ),
                "no_history": _drop_history(
                    str(record["context_id"]),
                    str(negative.get("poi_id", "")),
                    self.history_dropout,
                    self.seed,
                ),
                "history_char_limit": self.history_char_limit,
            }
            yield {
                "positive": build_record_prompt(record, record["positive_candidate"], **common),
                "negative": build_record_prompt(record, negative, **common),
            }

    def __iter__(self):
        worker = get_worker_info()
        rng = random.Random(self.seed + 1009 * self.epoch + (worker.id if worker else 0))
        buffer: list[dict[str, str]] = []
        for pair in self._pairs():
            buffer.append(pair)
            if len(buffer) >= self.shuffle_buffer:
                yield buffer.pop(rng.randrange(len(buffer)))
        while buffer:
            yield buffer.pop(rng.randrange(len(buffer)))


class PairCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, rows: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        positives = [row["positive"] for row in rows]
        negatives = [row["negative"] for row in rows]
        return self.tokenizer(
            positives + negatives,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
