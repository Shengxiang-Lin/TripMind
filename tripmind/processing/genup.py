"""GenUP adapters for transferable category-level travel preference learning."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .common import stable_id

USER_RE = re.compile(r"\bYou are user\s+(\d+)\b", re.IGNORECASE)
TARGET_RE = re.compile(r"\bwill visit POI id\s+(\d+)\b", re.IGNORECASE)
VISIT_RE = re.compile(
    r"\bvisited POI id\s+(\d+)\s+which is\s+(?:an?\s+)?(.+?)\s+and has Category id\s+(\d+)\b",
    re.IGNORECASE,
)


def infer_parquet_split(path: Path) -> str:
    value = path.as_posix().casefold()
    for split in ("validation", "test", "train"):
        if split in value:
            return split
    return "unspecified"


def iter_raw_rows(root: Path) -> Iterable[dict[str, str]]:
    paths = sorted(root.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet files found under {root}")
    for path in paths:
        split = infer_parquet_split(path)
        frame = pd.read_parquet(path, columns=["system_prompt", "inputs", "targets"])
        for row in frame.to_dict(orient="records"):
            system_prompt = str(row.get("system_prompt") or "").strip()
            inputs = str(row.get("inputs") or "").strip()
            targets = str(row.get("targets") or "").strip()
            if system_prompt and inputs and targets:
                yield {
                    "upstream_split": split,
                    "system_prompt": system_prompt,
                    "inputs": inputs,
                    "targets": targets,
                }


def parse_user_id(system_prompt: str) -> str | None:
    match = USER_RE.search(system_prompt)
    return match.group(1) if match else None


def parse_target_poi_id(target: str) -> str | None:
    match = TARGET_RE.search(target)
    return match.group(1) if match else None


def parse_history_visits(text: str) -> list[dict[str, str]]:
    return [
        {
            "poi_id": poi_id,
            "category": " ".join(category.split()),
            "category_id": category_id,
        }
        for poi_id, category, category_id in VISIT_RE.findall(text)
    ]


def context_identity(dataset_name: str, row: dict[str, str]) -> str:
    return stable_id(
        dataset_name,
        row["upstream_split"],
        row["system_prompt"],
        row["inputs"],
        row["targets"],
    )[:24]


def effective_split(
    upstream_split: str,
    context_id: str,
    validation_fraction: float = 0.1,
) -> str:
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if upstream_split in {"validation", "test"}:
        return upstream_split
    fraction = int(stable_id("genup_validation", context_id)[:12], 16) / 16**12
    return "validation" if fraction < validation_fraction else "train"


def collect_catalog_and_user_observed(
    root: Path,
    dataset_name: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]]]:
    observations: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    user_observed: dict[str, set[str]] = defaultdict(set)

    for row in iter_raw_rows(root):
        raw_user = (
            parse_user_id(row["system_prompt"])
            or stable_id(dataset_name, row["system_prompt"])[:16]
        )
        user_key = stable_id(dataset_name, "user", raw_user)[:20]
        target = parse_target_poi_id(row["targets"])
        if target:
            user_observed[user_key].add(target)
        for visit in parse_history_visits(row["inputs"]):
            user_observed[user_key].add(visit["poi_id"])
            observations[visit["poi_id"]][(visit["category"], visit["category_id"])] += 1

    catalog: dict[str, dict[str, Any]] = {}
    for poi_id, counter in observations.items():
        (category, category_id), majority = counter.most_common(1)[0]
        catalog[poi_id] = {
            "poi_id": poi_id,
            "category": category,
            "category_id": category_id,
            "metadata_observations": sum(counter.values()),
            "majority_observations": majority,
        }
    return catalog, user_observed


def candidate_payload(
    poi_id: str,
    catalog: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return dict(
        catalog.get(
            poi_id,
            {"poi_id": poi_id, "category": None, "category_id": None},
        )
    )


def category_key(value: str) -> str:
    import unicodedata

    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


class CategoryNegativeSampler:
    """Uniform category sampling, followed by a uniform unobserved POI."""

    def __init__(self, catalog, observed):
        self.observed = observed
        self.categories = defaultdict(list)
        self.cache = {}
        for _, candidate in sorted(catalog.items()):
            if candidate.get("category"):
                self.categories[category_key(candidate["category"])].append(candidate)

    def sample(self, context_id, user_key, positive, count=19):
        import hashlib

        if user_key not in self.cache:
            known = self.observed.get(user_key, set())
            self.cache[user_key] = {
                key: [c for c in candidates if c["poi_id"] not in known]
                for key, candidates in self.categories.items()
            }
        positive_key = category_key(positive["category"])
        eligible = {
            key: [
                c
                for c in candidates
                if c["category_id"] != positive["category_id"] and c["poi_id"] != positive["poi_id"]
            ]
            for key, candidates in self.cache[user_key].items()
            if key != positive_key
        }
        eligible = {key: values for key, values in eligible.items() if values}
        if len(eligible) < count:
            raise ValueError(f"Need {count} eligible negative categories; found {len(eligible)}")
        # Stable salt is part of the published dataset protocol.
        seed = int(
            hashlib.sha256(("tripmind-category-pool-20-seed42:" + context_id).encode()).hexdigest()[
                :16
            ],
            16,
        )
        rng = random.Random(seed)
        keys = rng.sample(sorted(eligible), count)
        return [
            dict(rng.choice(eligible[key]), negative_type="unobserved_poi_distinct_category")
            for key in keys
        ]


def context_record(
    raw,
    dataset_name,
    source_url,
    catalog,
    sampler,
    *,
    negatives_per_positive=19,
    validation_fraction=0.1,
    split_by_user=True,
):
    positive_id = parse_target_poi_id(raw["targets"])
    positive = candidate_payload(positive_id, catalog)
    if not positive.get("category") or not positive.get("category_id"):
        return None
    context_id = context_identity(dataset_name, raw)
    raw_user = (
        parse_user_id(raw["system_prompt"]) or stable_id(dataset_name, raw["system_prompt"])[:16]
    )
    user_key = stable_id(dataset_name, "user", raw_user)[:20]
    visits = parse_history_visits(raw["inputs"])
    negatives = sampler.sample(context_id, user_key, positive, negatives_per_positive)
    if split_by_user:
        bucket = int(stable_id("genup_user_split", user_key)[:12], 16) / 16**12
        split = "train" if bucket < 0.8 else "validation" if bucket < 0.9 else "test"
    else:
        split = effective_split(raw["upstream_split"], context_id, validation_fraction)
    return dict(
        schema_version=3,
        task="category_preference_ranking",
        source_dataset=dataset_name,
        source_url=source_url,
        context_id=context_id,
        upstream_split=raw["upstream_split"],
        split=split,
        user_key=user_key,
        profile_text=raw["system_prompt"],
        history_text=raw["inputs"],
        history_poi_ids=[v["poi_id"] for v in visits],
        history_categories=[v["category"] for v in visits],
        positive_candidate=positive,
        negative_candidates=negatives,
        target_text=raw["targets"],
        supervision="original_next_poi_category_vs_sampled_unobserved_different_categories",
        prompt_policy="category_semantics_only_no_dataset_local_poi_ids",
        evaluation_scope="sampled_cross_category_ranking_only",
    )


def iter_preference_contexts(
    root: Path,
    *,
    dataset_name: str,
    source_url: str,
    negatives_per_positive: int = 19,
    hard_negative_fraction: float = 0.0,
    validation_fraction: float = 0.1,
    split_by_user: bool = False,
):
    if hard_negative_fraction != 0.0:
        raise ValueError("Same-category negatives are not supported by category-only prompts")
    catalog, observed = collect_catalog_and_user_observed(root, dataset_name)
    sampler = CategoryNegativeSampler(catalog, observed)
    for raw in iter_raw_rows(root):
        try:
            record = context_record(
                raw,
                dataset_name,
                source_url,
                catalog,
                sampler,
                negatives_per_positive=negatives_per_positive,
                validation_fraction=validation_fraction,
                split_by_user=split_by_user,
            )
        except ValueError:
            continue
        if record is not None:
            yield record
