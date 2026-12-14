# Preference Training

[← Project overview](../README.md) · [Data](DATA.md) · [Evaluation](EVALUATION.md)

Follow [Data](DATA.md#download-and-prepare-data) to download the GenUP data, prepare the frozen cohort and download the public backbone first. Each context expands into nineteen positive-negative pairs; the pairwise loss is `softplus(negative_score - positive_score)`. The backbone remains frozen while LoRA and the scalar head are optimized.

## Maintained configuration

| Parameter | Maintained value |
|---|---:|
| Backbone | Qwen2.5-0.5B-Instruct |
| LoRA rank / trainable parameters | 8 / 4,400,001 |
| Epochs / seed | 3 / 42 |
| Maximum training contexts per source per epoch | 384 |
| Maximum validation contexts per source | 128 |
| Negatives / total candidates per context | 19 / 20 |
| Pair micro-batch / gradient accumulation | 16 / 1 |
| Learning rate / weight decay | 0.00005 / 0.01 |
| Warmup ratio | 0.05 |
| Maximum sequence length | 512 tokens |
| History limit | 1,000 characters |
| Profile dropout / history dropout | 0.25 / 0.10 |
| Checkpoint selection | Validation Pairwise Accuracy |
| Minimum selection improvement | 0.002 |
| Early stopping | Disabled |

Each selected context produces nineteen positive-negative pairs. Training and validation use deterministic per-source quotas (`--max-train-contexts-per-source` and `--max-validation-contexts-per-source`); set the quota at or above the available rows to use all contexts from that source. The backbone is frozen; LoRA and the scoring head are trained. Gradient checkpointing is enabled and cuDNN scaled-dot-product attention is disabled for the verified training runtime. Training and validation display tqdm progress.

### Train a single model

Choose a new output directory for every experiment:

```bash
nvidia-smi
.venv/bin/python -m training.prepare_data
.venv/bin/python -m training.train \
  --device cuda:0 --output models/runs/preference-new
```

`best/` contains the validation-selected checkpoint. `last/` contains the latest complete epoch. `recovery-0/` and `recovery-1/` alternate every 250 optimizer steps. Recovery checkpoints include optimizer, scheduler, random state, batch position, and running statistics. Use a checkpoint whose `progress.json` has `state_written: true`.

```bash
.venv/bin/python -m training.train \
  --device cuda:0 --output models/runs/preference-new \
  --resume-from models/runs/preference-new/last
```

Use the same data and training parameters when resuming; repeat any original command-line overrides. A completed run resumes without adding epochs. Start a separate experiment when changing the training protocol.

### Train the three input ablations

```bash
.venv/bin/python -m scripts.train_experiments \
  --output models/runs/ablation-new --devices cuda:0
```

The runner trains `full`, `no_history`, and `no_profile` with identical candidate pools and parameter defaults. A single device executes groups sequentially; multiple available devices can be supplied to `--devices`. The runner writes `experiment.json`, `status.json`, and one tqdm log per group.

After interruption, use the same parameters with `--resume`. The runner adopts a matching live worker or selects the most recent complete recovery checkpoint:

```bash
.venv/bin/python -m scripts.train_experiments \
  --output models/runs/ablation-new --devices cuda:0 --resume
```

For a functional smoke test, use a separate directory and a deliberately small budget:

```bash
.venv/bin/python -m scripts.train_experiments \
  --output run/smoke-experiment --devices cuda:0 \
  --epochs 1 --max-train-contexts-per-source 1 \
  --max-validation-contexts-per-source 1 --max-length 128
```

These smoke-test weights are not experimental results.

## Artifacts

The following paths are relative to `models/`, which is created locally by the download and training commands.

| Location | Contents |
|---|---|
| `base/qwen2.5-0.5b-instruct/` | Public pretrained backbone; download with `python -m scripts.download_model` |
| `preference/` | Maintained nineteen-negative inference checkpoint: LoRA, scoring head, tokenizer, and metadata |
| `runs/current/{full,no_history,no_profile}/` | Published nineteen-negative training runs, summaries, and recovery state |
| `runs/<experiment>/` | New single runs or three-group experiments |

Model weights are excluded from Git. Preserve original run manifests under `provenance/`. New training does not replace the active checkpoint; see [Deployment](DEPLOYMENT.md).

## Implementation layout

- `training/prepare_data.py`: frozen cohort preparation and identity validation.
- `training/dataset.py`: deterministic source sampling, pair construction and collation.
- `training/validation.py`: context-macro validation for checkpoint selection.
- `training/checkpoint.py`: optimizer, scheduler and random-state serialization.
- `training/train.py`: CLI, model initialization and optimization loop.

These modules retain the existing CLI, pair order, loss and recovery schema. Formal test aggregation remains in `evaluation/metrics.py`.
