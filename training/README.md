# Preference Training

TripMind maintains one ranking protocol: **one original next-POI positive and nineteen sampled negative categories per context**. Training, validation, and test all use twenty candidates. See the root [README](../README.md) for installation, complete commands, evaluation, and deployment.

## Entry points

```bash
.venv/bin/python -m training.prepare_data --ablations
.venv/bin/python -m training.train --device cuda:0 --output models/runs/preference-new
.venv/bin/python -m scripts.train_experiments --devices cuda:0 --output models/runs/ablation-new
```

Preparation reads raw GenUP NYC, Tokyo, and California data directly. `configs/preference_split.json` fixes context membership and expected shard hashes. The maintained cohort contains 4,500 training, 900 validation, and 2,103 test contexts, with source-user-disjoint splits. Negative sampling excludes all observed POIs for the source user and requires distinct category texts.

Defaults in `configs/config.yaml` match the maintained experiment: Qwen2.5-0.5B-Instruct, rank-8 LoRA, scalar scoring head, three epochs, seed 42, learning rate 0.00005, pair batch 16, accumulation 1, maximum sequence length 512, and at most 384 training contexts per source per epoch. Validation uses up to 128 contexts per source. Selection uses context-macro Pairwise Accuracy, minimum improvement 0.002, and conservative positive-last ties. Early stopping is disabled.

Profile dropout is 0.25 and history dropout is 0.10. The history limit is 1,000 characters. The backbone is frozen; LoRA and the scoring head contribute 4,400,001 trainable parameters. Each context expands to nineteen training pairs. Training and validation use tqdm.

## Recovery and outputs

Each run contains `best/`, `last/`, alternating `recovery-0/` and `recovery-1/`, and `train_summary.json`. Periodic recovery defaults to every 250 optimizer steps. A recovery directory is usable only after `progress.json` records `state_written: true`.

```bash
.venv/bin/python -m training.train --device cuda:0 \
  --output models/runs/preference-new \
  --resume-from models/runs/preference-new/last
```

Repeat the original training overrides. Recovery restores the optimizer, scheduler, RNG, epoch position, and accumulated statistics; changed data or parameters are rejected. An unchanged completed run adds no epochs. `--resume` on the experiment runner adopts verified live workers, skips completed groups, or resumes complete checkpoints.

The maintained published runs are under `models/runs/current/{full,no_history,no_profile}/`. Their original manifests are retained under `provenance/` so metadata normalization can be verified without modifying training state or shard bytes. New training outputs never overwrite `models/preference/`.
