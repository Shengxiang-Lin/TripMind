# TripMind

TripMind is a personalized travel-planning research system. It combines a learned category-preference scorer with constrained itinerary construction, local travel knowledge, route estimation, and optional external information services. The planner covers attractions, restaurants, accommodation, and direct intercity transport for a single destination.

The maintained training protocol uses **one positive and nineteen sampled negatives per context**. All training, validation, test, and input-ablation datasets contain twenty candidates. The implementation, default model, and reported results follow this protocol.

## System architecture

1. **Travel-data preparation** normalizes ChinaTravel and ChinaTravel-Sandbox records, cleans Chinese and English Wikivoyage articles, and builds a local sparse retrieval index.
2. **Preference-data preparation** converts GenUP next-POI supervision into fixed, source-user-disjoint category-ranking contexts.
3. **Preference learning** adapts Qwen2.5-0.5B-Instruct with rank-8 LoRA and a scalar scoring head using pairwise logistic loss.
4. **Itinerary construction** combines preference scores with opening hours, duration, transport, accommodation, meal, and budget constraints. Costs account for the travel party; accommodation accounts for rooms and nights.
5. **Application delivery** exposes the workflow through Gradio. DashScope and OpenRouteService can supplement local planning when configured.

The scorer receives profile text, historical categories, and candidate category semantics. It does not distinguish individual POIs sharing a category. Feasibility constraints are handled by the planner. Direct trains and flights, including an optional return journey, are supported; multi-destination tours and connecting services are outside the current implementation.

## Run the existing server installation

The maintained installation is located at `/home/lsx/code/TripMind` on `lsx@10.130.138.34`. Raw data, processed bundles, the public backbone, and trained adapters are already available there.

```bash
cd /home/lsx/code/TripMind
source /home/lsx/miniconda3/etc/profile.d/conda.sh
conda activate tripmind
.venv/bin/python -m scripts.run --device cpu --port 7861
```

Use an available CUDA device for faster scoring, for example `--device cuda:0`. Check GPU occupancy before starting a training or inference process.

To run and manage the application in the background:

```bash
.venv/bin/python -m scripts.run --background --device cpu --port 7861
.venv/bin/python -m scripts.run --status
tail -f logs/app.log
.venv/bin/python -m scripts.run --stop
```

The application listens on the server loopback interface. From a separate terminal on the client computer, establish a tunnel:

```bash
ssh -N -L 7861:127.0.0.1:7861 lsx@10.130.138.34
```

Open `http://127.0.0.1:7861` in the client browser. The active on-disk inference checkpoint is `models/preference/`, copied from `models/runs/current/full/best/`. Restart an existing application process after replacing its checkpoint.

## Installation and configuration

The verified runtime uses Linux, Python 3.11, and PyTorch 2.9.1 with CUDA 12.8. A project-local `.venv` isolates the pinned runtime from other conda environments. Executable entry points also select this runtime automatically when it is present.

For a new installation, activate a suitable Python environment and run:

```bash
bash scripts/setup.sh
```

The setup script installs the pinned dependencies and checks CUDA. `TRIPMIND_GPU_INDEX` selects the GPU used by that check, for example `TRIPMIND_GPU_INDEX=0 bash scripts/setup.sh`.

Default settings are in `configs/config.yaml`. Credentials and machine-specific settings belong in the ignored `configs/config.local.yaml`; use `configs/config.local.yaml.example` as a template for a new installation. Preserve an existing local configuration.

Configuration precedence is process environment / `.env`, then local YAML, then default YAML. In particular, `DASHSCOPE_API_KEY` and `ORS_API_KEY` override YAML credentials when set. Unsetting an obsolete variable allows the YAML value to take effect. Optional provider and device overrides include `TRIPMIND_ROUTE_PROVIDER`, `TRIPMIND_REALTIME_PROVIDER`, and `TRIPMIND_PREFERENCE_DEVICE`.

## Download and prepare data

```bash
.venv/bin/python -m scripts.download_data --source all --languages zh en
.venv/bin/python -m scripts.download_model
.venv/bin/python -m scripts.build_data --languages zh en
.venv/bin/python -m training.prepare_data --ablations
```

| Source | Raw location | Purpose |
|---|---|---|
| ChinaTravel | `data/raw/chinatravel/` | Travel requests and source records |
| ChinaTravel-Sandbox | `data/raw/chinatravel-sandbox/` | POIs, hotels, restaurants, and transport records |
| Wikivoyage, Chinese and English | `data/raw/wikivoyage/{zh,en}/` | Local travel knowledge |
| GenUP FourSquare NYC | `data/raw/genup-nyc/` | Preference supervision |
| GenUP FourSquare Tokyo | `data/raw/genup-tky/` | Preference supervision |
| GenUP Gowalla California | `data/raw/genup-ca/` | Preference supervision |

Downloads display Hugging Face or byte-based tqdm progress. `download_model` retrieves the public Qwen backbone only; it does not retrieve the project-trained adapters. A new installation must transfer the maintained inference checkpoint or train and evaluate its own.

Travel builds are versioned under `data/processed/production/runs/`; a successful build atomically updates `data/processed/production/current.json`. Preference preparation writes `data/processed/preference/` directly from the raw GenUP sources. It verifies existing shards instead of overwriting them. Frozen context IDs and expected shard hashes are recorded in `configs/preference_split.json`; incompatible raw revisions fail verification.

The optional `--ablations` flag creates `data/processed/ablations/no_history/` and `data/processed/ablations/no_profile/`. Both retain the same twenty candidates and context identities as the full-input dataset.

## Preference-learning protocol

Each context contains the original next-POI category as the positive and nineteen distinct negative category texts. Negatives are sampled uniformly over eligible categories, then uniformly over unobserved POIs within the sampled category. Sampling excludes the user's full raw observed-POI union and the positive category. Candidate POI IDs are unique. Unobserved POIs are sampled alternatives, not verified dislikes.

The fixed cohort contains 4,500 training, 900 validation, and 2,103 test contexts. Users are disjoint across splits within each source; the test cohort includes 400 source-scoped users. Profile text is compacted during preparation. Model prompts exclude dataset-local POI IDs and the answer label.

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

Each selected context produces nineteen positive-negative pairs. The backbone is frozen; LoRA and the scoring head are trained. Gradient checkpointing is enabled and cuDNN scaled-dot-product attention is disabled for the verified training runtime. Training and validation display tqdm progress.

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

## Evaluation and reports

Metrics are **HR@1/3/5/10**, **NDCG@1/3/5/10**, **MRR@5**, and pairwise accuracy. NDCG@1 equals HR@1 because each context has one positive. Final evaluation averages within each user, then within each source, and gives NYC, Tokyo, and California equal weight. Ties receive expected credit under uniform tie breaking. Paired comparisons use 5,000 source-stratified paired-user bootstrap samples.

Training validation uses context-macro metrics and conservative positive-last ties for checkpoint selection. Its values therefore have a different aggregation and tie policy from the final report. The validation `sampled_ndcg` field explicitly records its cutoff as twenty; formal report fields always include their cutoff.

Validate a new checkpoint before evaluating its fixed test cohort:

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

### Maintained test results

| Training input | HR@1 | HR@3 | HR@5 | HR@10 | NDCG@3 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 0.65007 | 0.85559 | 0.92174 | 0.97618 | 0.77191 | 0.79941 | 0.81712 |
| Without history | 0.63115 | 0.84993 | 0.90750 | 0.96784 | 0.76116 | 0.78491 | 0.80459 |
| Without profile | 0.50826 | 0.72080 | 0.81986 | 0.92688 | 0.63254 | 0.67350 | 0.70807 |

All three checkpoints were selected at epoch 3. Full input improves NDCG@5 over training without history by 0.01450, with a paired-user 95% interval of [0.00324, 0.02575]. The corresponding profile contrast is 0.12590 [0.10980, 0.14223]. These intervals are not adjusted for multiple comparisons.

These are single-seed results on a previously inspected fixed cohort. They establish performance within sampled category-ranking pools; they do not establish full-catalog recommendation quality or end-to-end travel satisfaction. User bootstrap intervals do not estimate training-seed variability. See [docs/RESULTS.md](docs/RESULTS.md) for interpretation and provenance.

### Activate an evaluated checkpoint

A candidate must pass the paired comparison against the currently active model: NDCG@5 improvement of at least 0.005 and a positive lower 95% confidence bound. The activation command verifies evidence identity, checks model loading, retains the previous checkpoint outside the project, and can restart the managed application:

```bash
.venv/bin/python -m scripts.activate \
  --checkpoint models/runs/preference-new/best \
  --evidence reports/evaluations/preference-new/test.json \
  --restart --device cpu --port 7861
```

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

## Repository layout

| Path | Responsibility |
|---|---|
| `app.py`, `styles/`, `assets/` | Gradio interface and presentation assets |
| `tripmind/` | Planner, providers, retrieval, preference scoring, and data processing |
| `training/prepare_data.py` | Direct nineteen-negative dataset preparation and identity validation |
| `training/train.py` | Pairwise LoRA training and recovery |
| `scripts/train_experiments.py` | Resumable three-group experiment runner |
| `evaluation/evaluate.py` | Checkpoint evaluation and paired comparison |
| `evaluation/experiments.py`, `evaluation/report.py` | Experiment metrics, figures, and English report |
| `evaluation/check*.py`, `tests/` | Functional checks and regression tests |
| `configs/` | Defaults, local-config template, and frozen cohort specification |
| `data/`, `models/`, `reports/` | Generated datasets, checkpoints, and experiment artifacts |

Downloaded data, model weights, credentials, prediction caches, and runtime outputs are excluded from Git. Previously superseded experiments are archived outside the project on the server. Published checkpoint metadata retains immutable original paths and preparation tags for reproducibility; those tags do not select another training implementation. Metadata-only migrations require identical shard hashes and the original manifest stored with the run.

For source maintenance, install `requirements-dev.txt` and format changed Python files with `python -m black <files>`. Formatting settings are recorded in `pyproject.toml`.
