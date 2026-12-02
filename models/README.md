# Model Artifacts

| Location | Contents |
|---|---|
| `base/qwen2.5-0.5b-instruct/` | Public pretrained backbone; download with `python -m scripts.download_model` |
| `preference/` | Maintained nineteen-negative inference checkpoint: LoRA, scoring head, tokenizer, and metadata |
| `runs/current/{full,no_history,no_profile}/` | Published nineteen-negative training runs, summaries, and recovery state |
| `runs/<experiment>/` | New single runs or three-group experiments |

Model weights are excluded from Git. Training does not overwrite the inference checkpoint. Evaluate a new checkpoint against the active model before using `python -m scripts.activate`; complete commands are in the root README.

Original published manifests under each run's `provenance/` support verified metadata-only dataset migrations. Preserve them when moving a run. The current experimental report is `reports/current/REPORT.md`.
