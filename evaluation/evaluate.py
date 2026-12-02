"""Evaluate a preference scorer; select on validation before opening test."""

from pathlib import Path
import argparse
import hashlib
import json
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime

if __name__ == "__main__":
    ensure_runtime()
import numpy as np
from tripmind.config import resolve_project_path
from tripmind.preference_prompt import build_record_prompt
from training.prepare_data import verify_dataset
from evaluation.metrics import read_rows, shuffled_rows, checkpoint_digest, metrics, difference
from tqdm import tqdm


def predict(
    rows,
    checkpoint,
    device,
    batch_size,
    views=("full", "no_history", "no_profile", "shuffled_history"),
    diagnostics=None,
):
    import torch
    from tripmind.preference_model import PreferenceScorer

    torch.backends.cuda.enable_cudnn_sdp(False)
    scorer = PreferenceScorer(checkpoint, device=device, batch_size=batch_size)
    scores = {}
    counts = {1 + len(r["negative_candidates"]) for r in rows}
    if counts != {20}:
        raise ValueError("Expected exactly 20 candidates per context")
    candidate_count = counts.pop()
    for view in views:
        records = shuffled_rows(rows) if view == "shuffled_history" else rows
        prompts = [
            build_record_prompt(
                row,
                candidate,
                no_history=view == "no_history",
                no_profile=view == "no_profile",
                history_char_limit=scorer.history_char_limit,
                history_format=scorer.metadata.get("history_format", "sequence"),
            )
            for row in records
            for candidate in [row["positive_candidate"], *row["negative_candidates"]]
        ]
        unique = list(dict.fromkeys(prompts))
        values = []
        if diagnostics is not None:
            lengths = [
                len(tokens) for tokens in scorer.tokenizer(unique, truncation=False)["input_ids"]
            ]
            diagnostics[view] = dict(
                unique_prompts=len(unique),
                over_limit=sum(n > scorer.max_length for n in lengths),
                max_length=scorer.max_length,
            )
        for start in tqdm(
            range(0, len(unique), batch_size), desc=checkpoint.name + " " + view, unit="batch"
        ):
            values.extend(scorer.score_prompts(unique[start : start + batch_size]))
        lookup = dict(zip(unique, values))
        scores[view] = (
            np.asarray([lookup[prompt] for prompt in prompts])
            .reshape(len(rows), candidate_count)
            .tolist()
        )
    del scorer
    torch.cuda.empty_cache()
    return scores


def config_digest(checkpoint):
    return hashlib.sha256((checkpoint / "preference_config.json").read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/preference")
    parser.add_argument("--baseline", help="Optional comparison checkpoint on the same cohort")
    parser.add_argument("--data-root", default="data/processed/preference")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--selection", help="Validation report that fixes a candidate before test")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--views",
        nargs="+",
        choices=["full", "no_history", "no_profile", "shuffled_history"],
        default=["full", "no_history", "no_profile", "shuffled_history"],
    )
    parser.add_argument(
        "--output", help="Report JSON, defaults to a fresh reports/evaluations directory"
    )
    args = parser.parse_args()
    if "full" not in args.views:
        parser.error("--views must include full")
    checkpoint = resolve_project_path(args.checkpoint)
    data = resolve_project_path(args.data_root)
    validation = verify_dataset(data)
    digest = checkpoint_digest(checkpoint)
    config_hash = config_digest(checkpoint)
    manifest_hash = hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
    if args.split == "test" and checkpoint != ROOT / "models/preference":
        if not args.selection:
            raise SystemExit("Run validation first, then pass its report with --selection")
        selection = json.loads(resolve_project_path(args.selection).read_text())
        if not (
            selection["split"] == "validation"
            and selection["model_sha256"] == digest
            and selection["config_sha256"] == config_hash
            and selection["dataset_sha256"] == manifest_hash
        ):
            raise SystemExit("Validation selection does not match this model/config/dataset")
    rows = read_rows(data, args.split)
    output = resolve_project_path(
        args.output or f"reports/evaluations/{datetime.now():%Y%m%d-%H%M%S}/{args.split}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise SystemExit("Use a new output path; existing evaluation reports are immutable")
    diagnostics = {}
    scores = predict(rows, checkpoint, args.device, args.batch_size, args.views, diagnostics)
    report = dict(
        checkpoint=str(checkpoint),
        split=args.split,
        model_sha256=digest,
        config_sha256=config_hash,
        dataset_sha256=manifest_hash,
        dataset=validation,
        evaluation_scope="sampled category ranking; repeated test runs are replication, not new independent evidence",
        tokenization=diagnostics,
        metrics={view: metrics(rows, values) for view, values in scores.items()},
        contrasts={
            view: difference(rows, scores["full"], scores[view])
            for view in args.views
            if view != "full"
        },
    )
    if args.baseline:
        baseline = resolve_project_path(args.baseline)
        base_scores = predict(rows, baseline, args.device, args.batch_size, ["full"])
        report["baseline"] = dict(
            checkpoint=str(baseline),
            model_sha256=checkpoint_digest(baseline),
            metrics=metrics(rows, base_scores["full"]),
        )
        report["candidate_minus_baseline"] = difference(rows, scores["full"], base_scores["full"])
        ndcg = report["candidate_minus_baseline"]["ndcg_at_5"]
        report["comparison_metric"] = "ndcg_at_5"
        report["passed"] = bool(ndcg["delta"] >= 0.005 and ndcg["ci95"][0] > 0)
    (output.with_name(output.stem + "-predictions.json")).write_text(json.dumps(scores))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("REPORT", output)


if __name__ == "__main__":
    main()
