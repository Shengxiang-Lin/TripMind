"""Context-macro validation used only for checkpoint selection.

Final user-macro and source-balanced test metrics remain in evaluation.metrics.
"""
from __future__ import annotations

import math
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Any

import torch

from training.dataset import iter_jsonl, iter_sampled, source_name, source_seed
from tripmind.preference_model import PreferenceScoringModel
from tripmind.preference_prompt import build_record_prompt


@torch.inference_mode()
def evaluate(
    model: PreferenceScoringModel,
    tokenizer,
    paths: list[Path],
    *,
    device: torch.device,
    max_length: int,
    history_char_limit: int,
    max_contexts: int | None,
    max_contexts_per_source: int | None = None,
    seed: int = 42,
    no_history: bool = False,
    history_format: str = "sequence",
) -> dict[str, Any]:
    model.eval()
    remaining = max_contexts
    overall = Counter()
    per_source = {}

    for path in paths:
        counts = Counter()
        records = (
            islice(iter_jsonl(path), remaining)
            if max_contexts_per_source is None
            else iter_sampled(path, max_contexts_per_source, source_seed(seed, path))
        )
        for record in records:
            candidates = [record["positive_candidate"], *record["negative_candidates"]]
            prompts = [
                build_record_prompt(
                    record,
                    candidate,
                    history_char_limit=history_char_limit,
                    no_history=no_history,
                    history_format=history_format,
                )
                for candidate in candidates
            ]
            batch = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            scores = model(batch["input_ids"], batch["attention_mask"]).float().cpu().tolist()
            positive = scores[0]
            negative_scores = scores[1:]
            counts["pairs"] += len(negative_scores)
            counts["wins"] += sum(positive > score for score in negative_scores)
            rank = 1 + sum(score >= positive for score in negative_scores)
            counts["hits"] += int(rank == 1)
            counts["rr"] += 1.0 / rank
            counts["ndcg"] += 1.0 / math.log2(rank + 1)
            counts["rank"] += rank
            counts["contexts"] += 1
        if max_contexts_per_source is None and remaining is not None:
            remaining -= counts["contexts"]
        overall.update(counts)
        per_source[source_name(path)] = validation_metrics(counts)

    model.train()
    return {"overall": validation_metrics(overall), "per_source": per_source}


def validation_metrics(counts: Counter) -> dict[str, Any]:
    contexts, pairs = counts["contexts"], counts["pairs"]
    return {
        "contexts": contexts,
        "pairs": pairs,
        "candidate_count": int(pairs / contexts) + 1 if contexts else 0,
        "sampled_ndcg_cutoff": int(pairs / contexts) + 1 if contexts else 0,
        "tie_policy": "conservative_positive_last",
        "pairwise_accuracy": counts["wins"] / pairs if pairs else 0.0,
        "sampled_hit_at_1": counts["hits"] / contexts if contexts else 0.0,
        "sampled_mrr": counts["rr"] / contexts if contexts else 0.0,
        "sampled_ndcg": counts["ndcg"] / contexts if contexts else 0.0,
        "average_positive_rank": counts["rank"] / contexts if contexts else 0.0,
    }
