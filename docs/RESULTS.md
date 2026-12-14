# Maintained Experimental Results

[← Project overview](../README.md) · [Evaluation](EVALUATION.md)

## Protocol

All reported training groups use one original next-POI positive and nineteen sampled negatives per context. The fixed test pool contains twenty distinct readable categories per context. The frozen cohort comprises 4,500 training, 900 validation, and 2,103 test contexts. The 400 test users are source-scoped: NYC contributes 80, Tokyo 160, and California 160. Users do not overlap between splits within a source.

The full-input model, the model trained without history, and the model trained without profile use the same context membership, candidate identities, training budget, and hyperparameters. Each uses three epochs, seed 42, a maximum of 384 training contexts per source per epoch, 128 validation contexts per source, pair batch 16, accumulation 1, and learning rate 0.00005. Selection uses validation context-macro Pairwise Accuracy and a minimum improvement of 0.002. All three selected checkpoints are from epoch 3.

The backbone is Qwen2.5-0.5B-Instruct with rank-8 LoRA and a scalar scoring head. There are 4,400,001 trainable parameters. The maximum input length is 512 tokens; prompts use compacted profile text, up to 1,000 historical characters, and candidate category semantics.

## Test ranking

| Training input | HR@1 | HR@3 | HR@5 | HR@10 | NDCG@3 | NDCG@5 | NDCG@10 | MRR@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 0.65007 | 0.85559 | 0.92174 | 0.97618 | 0.77191 | 0.79941 | 0.81712 | 0.75827 |
| Without history | 0.63115 | 0.84993 | 0.90750 | 0.96784 | 0.76116 | 0.78491 | 0.80459 | 0.74352 |
| Without profile | 0.50826 | 0.72080 | 0.81986 | 0.92688 | 0.63254 | 0.67350 | 0.70807 | 0.62486 |

Final metrics average first within each user, then within each source, and finally across the three equally weighted sources. Uniform tie breaking supplies expected rank credit. NDCG@1 equals HR@1. Pairwise accuracy and all explicit cutoffs are available in the generated CSV tables.

Full input minus training without history yields NDCG@5 delta 0.01450, with a 95% paired-user bootstrap interval of [0.00324, 0.02575]. Full input minus training without profile yields delta 0.12590 [0.10980, 0.14223]. Each contrast uses 5,000 source-stratified bootstrap samples. Intervals are not adjusted for multiple comparisons.

With the full trained model fixed, removing history at inference gives NDCG@5 0.77150, removing profile gives 0.68968, and shuffling history gives 0.76301. These interventions test dependence on the input; they are distinct from retraining an ablated model.

## Reproduction

```bash
.venv/bin/python -m evaluation.experiments \
  --runs-dir models/runs/current --output reports/current --device cpu
```

Matching cached predictions reproduce all metrics and figures without model inference. A fresh output directory requires inference on the requested device. The generated English report is `reports/current/REPORT.md`; six PNG/PDF figures are under `reports/current/figures/`, and the aggregate report bundle is `reports/tripmind-report.zip`.

The source cohort specification is `configs/preference_split.json`. Published run manifests are preserved under `models/runs/current/<group>/provenance/`. The directory cleanup changes metadata and paths; all nine full-input data shard hashes match the original published training shards. Cached scores are preserved and checked against the corresponding model, configuration, dataset, and context order.

## Scope and limitations

These results use one training seed and a previously inspected fixed cohort. They are replication results rather than new independent test evidence. An earlier, unused residual-statistics exploration aggregated a wider context pool; the maintained learned model does not use those residual statistics. This history and repeated test inspection limit claims about independent generalization.

Negatives are unobserved alternatives sampled across categories, not explicit negative feedback. Category-ranking performance in a sampled pool is not full-catalog POI retrieval performance. The scorer cannot distinguish POIs represented by the same category. The reported ranking metrics do not measure hotel selection, restaurant selection, transport feasibility, or itinerary satisfaction. Bootstrap intervals across users do not estimate training-seed variability.

## Historical maintenance verification

The December 2, 2026 maintenance record reported 54 unit tests, 11 CLI checks, successful data/model/history/trip/UI checks, identical intra-epoch resumed weights, and rejection of a changed resume learning rate. These are historical checks rather than new verification. The original maintenance record remains in Git history; current local outputs belong under `reports/checks/`.
