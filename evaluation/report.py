"""Publication figures and report for the maintained nineteen-negative protocol."""

from pathlib import Path
import csv
import json
import re
import zipfile

GROUPS = ("full", "no_history", "no_profile")
LABELS = {"full": "Full input", "no_history": "Without history", "no_profile": "Without profile"}
KEYS = [
    "hr_at_1",
    "hr_at_3",
    "hr_at_5",
    "hr_at_10",
    "ndcg_at_3",
    "ndcg_at_5",
    "ndcg_at_10",
    "mrr_at_5",
]


def render(output, runs, results, inference, contrasts, inference_contrasts, curves):
    output = Path(output)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figures = output / "figures"
    figures.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / (name + ".png"), dpi=220)
        fig.savefig(figures / (name + ".pdf"))
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for group in GROUPS:
        h = [r for r in curves if r["group"] == group]
        x = [r["epoch"] for r in h]
        for ax, key in zip(axes, ["loss", "train_pairwise", "validation_pairwise"]):
            ax.plot(x, [r[key] for r in h], "-o", label=LABELS[group])
    for ax, title in zip(
        axes,
        ["Training pairwise loss", "Training pairwise accuracy", "Validation pairwise (selection)"],
    ):
        ax.set(title=title, xlabel="Epoch", xticks=sorted({r["epoch"] for r in curves}))
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    save(fig, "training_epochs")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    batch_rows = []
    for group in GROUPS:
        points = {}
        logfile = Path(runs) / (group + ".log")
        for line in logfile.read_text().splitlines() if logfile.exists() else []:
            m = re.search(r"epoch (\d+)/\d+:.*loss=([\d.]+), pair_acc=([\d.]+), step=(\d+)", line)
            if m:
                ep, loss, accuracy, step = m.groups()
                points[(int(ep), int(step))] = (float(loss), float(accuracy))
        points = sorted(points.items())
        for ax, i in zip(axes, [0, 1]):
            ax.plot([k[1] for k, v in points], [v[i] for k, v in points], label=LABELS[group])
        batch_rows.extend(
            dict(
                group=group,
                epoch=k[0],
                optimizer_step=k[1],
                running_loss=v[0],
                running_pairwise=v[1],
            )
            for k, v in points
        )
    for ax, title in zip(
        axes, ["Logged running loss (resets each epoch)", "Logged running pairwise accuracy"]
    ):
        ax.set(title=title, xlabel="Optimizer step")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    save(fig, "training_steps")
    if batch_rows:
        with (output / "batch_training_curves.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(batch_rows[0]))
            w.writeheader()
            w.writerows(batch_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ks = [1, 3, 5, 10]
    for group in GROUPS:
        for ax, key in zip(axes, ["hr", "ndcg"]):
            ax.plot(
                ks,
                [results[group]["metrics"][f"{key}_at_{k}"] for k in ks],
                "-o",
                label=LABELS[group],
            )
    for ax, title in zip(axes, ["Sampled HR@K (20 candidates)", "Sampled NDCG@K (20 candidates)"]):
        ax.set(title=title, xlabel="K", xticks=ks, ylim=(0, 1))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    save(fig, "test_topk")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in zip(
        axes, ["hr_at_1", "hr_at_5", "ndcg_at_5"], ["HR@1", "HR@5", "NDCG@5"]
    ):
        bars = ax.bar(
            [LABELS[g] for g in GROUPS],
            [results[g]["metrics"][key] for g in GROUPS],
            color=["#276FBF", "#F29E4C", "#57A773"],
        )
        ax.bar_label(bars, fmt="%.4f", padding=3)
        ax.set(title=title, ylim=(0, 1))
        ax.tick_params(axis="x", rotation=22)
    save(fig, "training_ablations")
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, g in enumerate(GROUPS[1:]):
        c = contrasts[g]["ndcg_at_5"]
        a, b = c["ci95"]
        ax.errorbar(c["delta"], i, xerr=[[c["delta"] - a], [b - c["delta"]]], fmt="o", capsize=5)
    ax.axvline(0, color="black", linestyle="--")
    ax.set(
        yticks=[0, 1],
        yticklabels=["Full minus no history", "Full minus no profile"],
        xlabel="NDCG@5 difference, paired-user 95% CI",
    )
    save(fig, "training_confidence")
    fig, ax = plt.subplots(figsize=(9, 4))
    names = ["full", *inference]
    values = [results["full"]["metrics"]["ndcg_at_5"]] + [
        r["metrics"]["ndcg_at_5"] for r in inference.values()
    ]
    bars = ax.bar(names, values, color=["#276FBF", "#F29E4C", "#57A773", "#CA5C5C"])
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set(title="19-negative full model: inference perturbations", ylabel="NDCG@5", ylim=(0, 1))
    save(fig, "inference_ablations")
    write_report(output, results, inference, contrasts, inference_contrasts)
    package_report(output)


def write_report(output, results, inference, contrasts, inference_contrasts):
    protocol = json.loads((output / "protocol.json").read_text())
    config = protocol["training"]
    m = results["full"]["metrics"]
    lines = [
        "# TripMind: Nineteen-Negative Preference Ranking",
        "",
        "## Experimental protocol",
        "",
        f"The maintained protocol contains one positive next-POI category and nineteen sampled negative categories per context. Results below use {m['contexts']} contexts from {m['users']} source-scoped users, with twenty candidates per context.",
        "",
        f"The backbone is Qwen2.5-0.5B-Instruct, adapted with rank-{config['lora_rank']} LoRA and a scalar scoring head. The backbone is frozen. Training uses seed {config['seed']}, {config['epochs']} epochs, up to {config['max_train_contexts_per_source']} contexts per source per epoch, learning rate {config['learning_rate']}, micro-batch {config['batch_size']} pairs, gradient accumulation {config['gradient_accumulation_steps']}, and maximum sequence length {config['max_length']}.",
        "",
        "Checkpoint selection uses validation context-macro Pairwise Accuracy with a minimum improvement of 0.002. Test scores are not used to select an epoch. Training validation uses conservative positive-last ties; final ranking metrics average over uniformly broken ties. Formal test metrics first average within each user, then within each source, and finally weight the three sources equally.",
        "",
        "Negatives are sampled uniformly by eligible readable category, then uniformly from unobserved POIs in that category. Unobserved does not establish user dislike. Candidate POI IDs and category texts are distinct within every context. The scorer uses category semantics; it does not distinguish POIs within a category.",
        "",
        "## Training ablations",
        "",
        "| Input variant | Selected epoch | HR@1 | HR@3 | HR@5 | HR@10 | NDCG@3 | NDCG@5 | NDCG@10 | MRR@5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        r = results[group]
        lines.append(
            "|"
            + group
            + "|"
            + str(r["selected_epoch"])
            + "|"
            + "|".join(f'{r["metrics"][k]:.5f}' for k in KEYS)
            + "|"
        )
    lines += [
        "",
        "NDCG@1 equals HR@1 under this single-positive protocol and is included in the CSV output rather than duplicated here.",
        "",
        "## Paired contrasts",
        "",
        "Full input minus each training ablation, measured by NDCG@5. Intervals use 5,000 source-stratified paired-user bootstrap samples; they are not adjusted for multiple comparisons.",
        "",
    ]
    for group in GROUPS[1:]:
        c = contrasts[group]["ndcg_at_5"]
        a, b = c["ci95"]
        conclusion = (
            "The interval excludes zero in favor of full input."
            if a > 0
            else (
                "The interval excludes zero in favor of the ablation."
                if b < 0
                else "The interval includes zero; a clear advantage is not established."
            )
        )
        lines.append(f"- {group}: delta {c['delta']:.5f}, 95% CI [{a:.5f}, {b:.5f}]. {conclusion}")
    lines += [
        "",
        "## Inference perturbations",
        "",
        "| Input view | NDCG@5 |",
        "|---|---:|",
        f"| full | {m['ndcg_at_5']:.5f} |",
    ]
    for view, result in inference.items():
        lines.append(f"| {view} | {result['metrics']['ndcg_at_5']:.5f} |")
    lines += ["", "## Figures", ""]
    for name, title in [
        ("training_epochs", "Epoch training and validation curves"),
        ("training_steps", "Logged running training measurements"),
        ("test_topk", "Sampled Top-K ranking"),
        ("training_ablations", "Training input ablations"),
        ("training_confidence", "Paired-user confidence intervals"),
        ("inference_ablations", "Inference perturbations"),
    ]:
        lines.extend([f"![{title}](figures/{name}.png)", ""])
    lines += ["Cohort provenance: " + protocol["cohort"], ""]
    lines += [
        "",
        "## Interpretation and limitations",
        "",
        "These are single-seed results on a fixed source-user-disjoint cohort. This test cohort has been inspected during earlier development, so it is not a fresh final holdout. Bootstrap intervals describe variation across these users, not variation across training seeds.",
        "",
        "Ranking is evaluated within sampled category pools. These values do not measure full-catalog POI retrieval, hotel quality, restaurant quality, transport feasibility, or end-to-end itinerary satisfaction. The travel planner applies those constraints separately.",
        "",
        "Stored checkpoint metadata retains the paths and immutable dataset manifest used during the original training. The maintained pipeline verifies the underlying shard hashes before accepting a metadata-only manifest migration.",
        "",
        "## Artifacts",
        "",
        "- `results.csv`: explicit HR@1/3/5/10, NDCG@1/3/5/10, MRR@5, and pairwise accuracy.",
        "- `per_source.csv`: results for each source.",
        "- `training_curves.csv` and `batch_training_curves.csv`: epoch and logged batch measurements.",
        "- `inference_results.csv`: inference perturbation metrics.",
        "- `protocol.json`: dataset identity and original training parameters.",
        "- `figures/`: PNG and PDF figures.",
        "- `cache/`: frozen prediction evidence used to reproduce metrics without repeating inference.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def package_report(output):
    archive = output.parent / "tripmind-report.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
        for path in sorted(output.rglob("*")):
            if path.is_file() and "cache" not in path.relative_to(output).parts:
                package.write(path, Path("tripmind-report") / path.relative_to(output))
