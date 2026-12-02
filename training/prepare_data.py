"""Build and validate the frozen one-positive, nineteen-negative preference dataset."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime

if __name__ == "__main__":
    ensure_runtime()
from tqdm import tqdm
from tripmind.config import get_config, resolve_project_path
from tripmind.processing.genup import (
    CategoryNegativeSampler,
    category_key,
    collect_catalog_and_user_observed,
    context_identity,
    context_record,
    iter_raw_rows,
)

SOURCES = {"nyc": "FourSquare-NYC-POI", "tky": "FourSquare-TKY-POI", "ca": "Gowalla-CA-POI"}
NEGATIVES = 19
CANDIDATES = 20
GROUPS = ("full", "no_history", "no_profile")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compact_profile(value):
    value = re.sub(r"^\s*You are user\s+\d+\s*(?:and\s+)?", "", value, flags=re.I)
    pieces = []
    for pattern in [
        r"(Age:.*?)(?=You have|User \d+|$)",
        r"preferences:\s*(.*?)(?=You have|User \d+|$)",
        r"routines:\s*(.*?)(?=User \d+|$)",
    ]:
        match = re.search(pattern, value, flags=re.S | re.I)
        if match:
            pieces.append(" ".join(match.group(1).split()))
    return ("; ".join(pieces) or " ".join(value.split()))[:900]


def build_manifest(protocol, ablation="full", artifacts=None):
    return dict(
        schema_version=1,
        task="category_preference_ranking",
        evaluation_scope="sampled_cross_category_ranking_only",
        candidate_semantics="category_only",
        negatives_per_positive=NEGATIVES,
        candidates_per_context=CANDIDATES,
        unique_candidate_categories=True,
        split_policy="frozen_source_user_disjoint",
        split_protocol="configs/preference_split.json",
        seed=protocol["seed"],
        sampling="Uniform eligible category, then uniform unobserved POI; fixed per-context seed.",
        observed_policy="Exclude the full raw observed-POI union for the source user; unobserved does not imply dislike.",
        cohort_note=protocol["cohort_note"],
        source_audit=protocol["source_audit"],
        ablation=ablation,
        artifacts=artifacts or protocol["artifacts"],
    )


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def verify_dataset(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("negatives_per_positive") != NEGATIVES:
        raise ValueError("The maintained training pipeline requires exactly 19 negatives")
    if any(n != NEGATIVES for n in manifest.get("split_negatives_per_positive", {}).values()):
        raise ValueError("Every split must use 19 negatives")
    users = {s: set() for s in ("train", "validation", "test")}
    counts = {s: 0 for s in users}
    artifacts = manifest.get("artifacts", {})
    if not artifacts:
        raise ValueError("Dataset manifest must contain shard digests")
    if {p.name for p in root.glob("*.jsonl")} != set(artifacts):
        raise ValueError("Dataset shards differ from the manifest")
    for filename, expected in artifacts.items():
        file = root / filename
        if file.parent != root or not filename.endswith(".jsonl"):
            raise ValueError("Invalid shard path")
        if digest(file) != expected:
            raise ValueError("Dataset digest mismatch: " + filename)
        expected_split = file.stem.rsplit("-", 1)[1]
        with file.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                split = row["split"]
                if split != expected_split or split not in users:
                    raise ValueError("Shard/split mismatch")
                candidates = [row["positive_candidate"], *row["negative_candidates"]]
                if len(candidates) != CANDIDATES:
                    raise ValueError("Expected one positive and nineteen negatives")
                if len({category_key(c["category"]) for c in candidates}) != CANDIDATES:
                    raise ValueError("Candidate categories must be semantically distinct")
                if len({c["poi_id"] for c in candidates}) != CANDIDATES:
                    raise ValueError("Candidate POI IDs must be distinct")
                positive_id = candidates[0]["category_id"]
                if any(c["category_id"] == positive_id for c in candidates[1:]):
                    raise ValueError("Negative category ID matches the positive")
                if set(row.get("history_poi_ids", [])) & {c["poi_id"] for c in candidates[1:]}:
                    raise ValueError("A sampled negative appears in the current history")
                users[split].add(row["user_key"])
                counts[split] += 1
    if any(
        users[a] & users[b]
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
    ):
        raise ValueError("User leakage across splits")
    return dict(
        contexts=counts,
        users={s: len(v) for s, v in users.items()},
        candidates_per_context=CANDIDATES,
    )


def prepare_ablations(root, output=None):
    root = Path(root)
    verify_dataset(root)
    output = Path(output) if output else root.parent / "ablations"
    result = {"full": root}
    source_manifest = json.loads((root / "manifest.json").read_text())
    for group in GROUPS[1:]:
        target = output / group
        result[group] = target
        if (target / "manifest.json").exists():
            saved = json.loads((target / "manifest.json").read_text())
            if saved.get("source_manifest_sha256") != digest(root / "manifest.json"):
                raise ValueError("Ablation source changed; choose a new output directory")
            verify_dataset(target)
            continue
        if target.exists() and any(target.iterdir()):
            raise ValueError("Refusing to overwrite a partial ablation dataset")
        target.mkdir(parents=True, exist_ok=True)
        artifacts = {}
        for name in source_manifest["artifacts"]:
            with (root / name).open() as source, (target / name).open("w") as destination:
                for line in source:
                    row = json.loads(line)
                    row["history_categories" if group == "no_history" else "profile_text"] = (
                        [] if group == "no_history" else ""
                    )
                    destination.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            artifacts[name] = digest(target / name)
        manifest = dict(
            source_manifest,
            ablation=group,
            artifacts=artifacts,
            source_manifest_sha256=digest(root / "manifest.json"),
        )
        write_json(target / "manifest.json", manifest)
        verify_dataset(target)
    return result


def validate_resume_manifest(data_root, checkpoint, saved_hash):
    """Allow metadata-only migration only when the original shard digests match."""
    current = Path(data_root) / "manifest.json"
    if not saved_hash:
        raise ValueError("Resume checkpoint has no dataset identity")
    if saved_hash == digest(current):
        return
    original = Path(checkpoint).parent / "provenance/dataset_manifest.json"
    if not original.is_file() or digest(original) != saved_hash:
        raise ValueError("Training dataset manifest changed since checkpoint")
    old = json.loads(original.read_text())
    new = json.loads(current.read_text())
    if old.get("negatives_per_positive") != NEGATIVES or old.get("artifacts") != new.get(
        "artifacts"
    ):
        raise ValueError("Resume data differs from the original training shards")
    verify_dataset(data_root)
    print(
        "Verified metadata-only manifest migration; training shard bytes are unchanged.", flush=True
    )


def prepare(output):
    output = Path(output)
    if (output / "manifest.json").exists():
        print("VERIFIED", json.dumps(verify_dataset(output)))
        return
    if output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to overwrite an incomplete/nonempty dataset")
    protocol = json.loads((ROOT / "configs/preference_split.json").read_text())
    raw_root = resolve_project_path(get_config()["data"]["raw_dir"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".preference-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for source, dataset in SOURCES.items():
            ids = protocol["records"][source]
            wanted = {cid for values in ids.values() for cid in values}
            catalog, observed = collect_catalog_and_user_observed(
                raw_root / f"genup-{source}", dataset
            )
            sampler = CategoryNegativeSampler(catalog, observed)
            found = {}
            for raw in tqdm(
                iter_raw_rows(raw_root / f"genup-{source}"),
                desc=f"Prepare {source}",
                unit="raw row",
            ):
                cid = context_identity(dataset, raw)
                if cid in wanted:
                    row = context_record(
                        raw,
                        dataset,
                        f"https://huggingface.co/datasets/w11wo/{dataset}",
                        catalog,
                        sampler,
                    )
                    if row is not None:
                        found[cid] = row
            if set(found) != wanted:
                raise ValueError(f"Raw data no longer matches the frozen contexts: {source}")
            for split, context_ids in ids.items():
                file = stage / f"{source}-{split}.jsonl"
                with file.open("w") as stream:
                    for cid in context_ids:
                        row = found[cid]
                        # Immutable provenance tags retain byte-identical published shards.
                        row = dict(
                            row,
                            original_user_split=row["split"],
                            split=split,
                            profile_text=compact_profile(row["profile_text"]),
                            preparation="v3_parameter_unseen_user_holdout",
                            candidate_pool_protocol="uniform_category_20_nested_5_seed42",
                        )
                        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                if digest(file) != protocol["artifacts"][file.name]:
                    raise ValueError("Reproduced shard differs: " + file.name)
        write_json(stage / "manifest.json", build_manifest(protocol))
        print("PREPARED", json.dumps(verify_dataset(stage)))
        output.mkdir(exist_ok=True)
        for file in stage.iterdir():
            file.rename(output / file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/preference")
    parser.add_argument(
        "--ablations", action="store_true", help="Also prepare nineteen-negative input ablations"
    )
    args = parser.parse_args()
    output = resolve_project_path(args.output)
    prepare(output)
    if args.ablations:
        print("ABLATIONS", {k: str(v) for k, v in prepare_ablations(output).items()})


if __name__ == "__main__":
    main()
