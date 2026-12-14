# Evaluation

[← Project overview](../README.md) · [Results](RESULTS.md)

## Evaluation and reports

Metrics are **HR@1/3/5/10**, **NDCG@1/3/5/10**, **MRR@5**, and pairwise accuracy. NDCG@1 equals HR@1 because each context has one positive. Final evaluation averages within each user, then within each source, and gives NYC, Tokyo, and California equal weight. Ties receive expected credit under uniform tie breaking. Paired comparisons use 5,000 source-stratified paired-user bootstrap samples.

Training validation uses context-macro metrics and conservative positive-last ties for checkpoint selection. Its values therefore have a different aggregation and tie policy from the final report. The validation `sampled_ndcg` field explicitly records its cutoff as twenty; formal report fields always include their cutoff.

Validate a new checkpoint before evaluating its fixed test cohort. For a first installation without an existing active checkpoint, omit `--baseline models/preference` in the test command; the result is a standalone evaluation rather than an activation comparison:

```bash
.venv/bin/python -m evaluation.evaluate \
  --checkpoint models/runs/preference-new/best \
  --split validation --device cuda:0 \
  --output reports/evaluations/preference-new/validation.json

.venv/bin/python -m evaluation.evaluate \
  --checkpoint models/runs/preference-new/best \
  --baseline models/preference --split test --device cuda:0 \
  --selection reports/evaluations/preference-new/validation.json \
  --output reports/evaluations/preference-new/test.json
```

The default evaluation includes full input, removed history, removed profile, and shuffled history. Add `--views full` when only the primary ranking result is required. Existing evaluation output files are immutable; choose a new path for another run.

Generate the maintained report without retraining:

```bash
.venv/bin/python -m evaluation.experiments \
  --runs-dir models/runs/current --output reports/current --device cpu
```

Verified prediction caches are reused. Model weights, model configuration, dataset manifest, and context order must match; mismatched caches are rejected. For a new three-group experiment, replace `--runs-dir` with its output directory and choose a new report directory. Missing predictions are computed on the requested device.

The report contains English analysis, CSV metric tables, epoch and logged batch curves, Top-K plots, training ablations, confidence intervals, and inference perturbations. PNG and PDF figures are written to `figures/`. A shareable aggregate-only ZIP is created as `tripmind-report.zip` in the report directory's parent; prediction caches are excluded.

The maintained artifacts are:

- `reports/current/REPORT.md`: current English experimental report.
- `reports/current/results.csv`: primary metrics for the three training groups.
- `reports/current/figures/`: six figures, each in PNG and PDF format.
- `reports/tripmind-report.zip`: report bundle.
- `models/runs/current/{full,no_history,no_profile}/`: published training checkpoints and recovery state.

## Verification

```bash
# Offline data, model, history sensitivity, itinerary, and HTTP interface checks
.venv/bin/python -m evaluation.check --device cpu

# Compare uninterrupted and intra-epoch resumed nineteen-negative training
.venv/bin/python -m evaluation.check_resume --device cuda:0

# Optional: also exercise the configured external APIs
.venv/bin/python -m evaluation.check --device cpu --live
```

Check results and logs are written to `reports/checks/`. The optional live check consumes the configured API services. The offline check selects local providers.

Full checks require processed data and a loadable active checkpoint; they are distinct from unit-only verification.
