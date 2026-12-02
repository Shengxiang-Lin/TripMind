"""Evaluate nineteen-negative training ablations and generate the current report."""

from pathlib import Path
import argparse
import json
import csv
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime

if __name__ == "__main__":
    ensure_runtime()
from evaluation.evaluate import predict, config_digest
from evaluation.metrics import METRIC_KEYS, checkpoint_digest, difference, metrics, read_rows
from training.prepare_data import (
    GROUPS,
    digest,
    prepare_ablations,
    validate_resume_manifest,
    verify_dataset,
    write_json,
)
from tripmind.config import resolve_project_path


def write_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="models/runs/current")
    parser.add_argument("--data-root", default="data/processed/preference")
    parser.add_argument("--output", default="reports/current")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    runs, output = resolve_project_path(args.runs_dir), resolve_project_path(args.output)
    data = prepare_ablations(resolve_project_path(args.data_root))
    output.mkdir(parents=True, exist_ok=True)
    (output / "cache").mkdir(exist_ok=True)
    summaries, predictions, results = {}, {}, {}
    for group in GROUPS:
        checkpoint = runs / group / "best"
        summary_path = runs / group / "train_summary.json"
        if not summary_path.exists():
            raise SystemExit(f"Training is incomplete: {summary_path}")
        summary = json.loads(summary_path.read_text())
        if summary["completed_epochs"] < summary["run_config"]["epochs"]:
            raise SystemExit(f"Training is incomplete for {group}")
        verify_dataset(data[group])
        validate_resume_manifest(
            data[group], checkpoint, summary["run_config"]["dataset_manifest_sha256"]
        )
        summaries[group] = summary
        rows = read_rows(data[group], "test")
        views = (
            ["full", "no_history", "no_profile", "shuffled_history"]
            if group == "full"
            else ["full"]
        )
        missing = []
        for view in views:
            path = output / "cache" / f"{group}-{view}.json"
            if not path.exists():
                missing.append(view)
                continue
            saved = json.loads(path.read_text())
            valid = (
                saved["model_sha256"] == checkpoint_digest(checkpoint)
                and saved["preference_config_sha256"] == config_digest(checkpoint)
                and saved["dataset_manifest_sha256"] == digest(data[group] / "manifest.json")
                and saved["context_ids"] == [r["context_id"] for r in rows]
            )
            if not valid:
                raise ValueError(f"Prediction cache identity mismatch: {path}; use a new --output")
        if missing:
            diagnostics = {}
            scores = predict(rows, checkpoint, args.device, args.batch_size, missing, diagnostics)
            for view in missing:
                saved = dict(
                    group=group,
                    view=view,
                    training_negatives=19,
                    evaluation_candidates=20,
                    checkpoint=str(checkpoint),
                    scores=scores[view],
                    context_ids=[r["context_id"] for r in rows],
                    model_sha256=checkpoint_digest(checkpoint),
                    preference_config_sha256=config_digest(checkpoint),
                    dataset_manifest_sha256=digest(data[group] / "manifest.json"),
                    tokenization=diagnostics[view],
                )
                write_json(output / "cache" / f"{group}-{view}.json", saved)
        predictions[group] = {}
        for view in views:
            saved = json.loads((output / "cache" / f"{group}-{view}.json").read_text())
            saved["metrics"] = metrics(rows, saved["scores"])
            saved["selected_epoch"] = json.loads(
                (checkpoint / "preference_config.json").read_text()
            )["training_epoch"]
            predictions[group][view] = saved
        results[group] = predictions[group]["full"]
    rows = read_rows(data["full"], "test")
    assert all(r["context_ids"] == [x["context_id"] for x in rows] for r in results.values())
    contrasts = {
        g: difference(rows, results["full"]["scores"], results[g]["scores"]) for g in GROUPS[1:]
    }
    inference = {v: r for v, r in predictions["full"].items() if v != "full"}
    inference_contrasts = {
        v: difference(rows, results["full"]["scores"], r["scores"]) for v, r in inference.items()
    }
    write_json(output / "contrasts.json", contrasts)
    write_json(output / "inference_contrasts.json", inference_contrasts)
    table, sources, curves = [], [], []
    for group, result in results.items():
        table.append(
            dict(
                group=group,
                selected_epoch=result["selected_epoch"],
                **{k: result["metrics"][k] for k in METRIC_KEYS},
            )
        )
        for source, values in result["metrics"]["per_source"].items():
            sources.append(dict(group=group, source=source, **{k: values[k] for k in METRIC_KEYS}))
        for h in summaries[group]["history"]:
            curves.append(
                dict(
                    group=group,
                    epoch=h["epoch"],
                    optimizer_step=h["global_step"],
                    loss=h["train_loss"],
                    train_pairwise=h["train_pairwise_accuracy"],
                    validation_pairwise=h["validation"]["overall"]["pairwise_accuracy"],
                    validation_ndcg_at_20=h["validation"]["overall"]["sampled_ndcg"],
                )
            )
    for name, values in [
        ("results", table),
        ("per_source", sources),
        ("training_curves", curves),
        (
            "inference_results",
            [
                dict(view=v, **{k: r["metrics"][k] for k in METRIC_KEYS})
                for v, r in predictions["full"].items()
            ],
        ),
    ]:
        write_csv(output / (name + ".csv"), values)
    protocol = dict(
        training_negatives=19,
        candidates_per_context=20,
        groups=list(GROUPS),
        training=summaries["full"]["run_config"],
        source_manifest_sha256=digest(data["full"] / "manifest.json"),
        cohort=json.loads((data["full"] / "manifest.json").read_text())["cohort_note"],
        checkpoint_sha256={g: r["model_sha256"] for g, r in results.items()},
    )
    write_json(output / "protocol.json", protocol)
    from evaluation.report import render

    render(output, runs, results, inference, contrasts, inference_contrasts, curves)
    print("REPORT COMPLETED", output)


if __name__ == "__main__":
    main()
