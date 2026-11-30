# Expanded personalization experiment v3

Run on `/home/lsx/code/TripMind`, server `10.130.138.34`.

The existing v2 remains the baseline. Two candidates start from the same original
Qwen2.5-0.5B base, use the same data/seed and differ in history representation:
chronological categories, or recent categories plus per-category visit counts.
The format is stored in checkpoint metadata and used during both training and
runtime inference. Existing checkpoints default to the original sequence format.

## Data and scope

Each source contributes 1,500 training contexts and 300 validation contexts:
4,500 training, 900 validation total. The new test has 2,103 contexts from
400 users (NYC 80, TKY 160, CA 160). Every test user is absent from the deployed
Qwen training subset, the new training subset and the validation set. The new
panel comes from unused users in the original training pool; it is not an
external dataset. Earlier unused residual-statistics experiments had aggregated
that pool, but neither the deployed v2 nor these Qwen-only v3 candidates use
that residual or its counts. This provenance is explicitly recorded in the
immutable dataset manifest.

The old test panels are not used to select the candidates. Source-provided
profiles and original next-category positives/four sampled negatives are retained;
no itinerary answers or within-category labels are invented.

## Training and selection

Both runs use rank-8 LoRA, learning rate 5e-5, history dropout 0.10, profile dropout
0.25, max length 512, and up to three epochs. Validation nDCG chooses the epoch;
patience one and minimum improvement .002 stop an unhelpful extra epoch. GPU
batch size eight with two accumulation steps keeps effective batch size sixteen.
The GPU-compatible overlay is `work/joint/runtime-cu128`.

An initial non-checkpointed CUDA run failed with an illegal-instruction kernel
error. The exact cause was not established. The rerun uses gradient checkpointing
and disables the optional cuDNN SDPA backend using the [PyTorch backend
controls](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
The original failure logs remain under `work/personalization_v3/failed-*`.

Alternating recovery checkpoints are saved every 250 optimizer steps. Each stores
adapter/head, optimizer, scheduler, RNG and current-epoch batch/loss counters.
`evaluation/training_resume.py` compares continuous versus intra-epoch resumed
LoRA training; both adapter and head weights matched exactly in that fixture.
A completed `progress.json` identifies each fully written recovery point.

After both runs, the full validation panel selects between v2 and the candidates.
If v2 wins, the new test remains unopened. Otherwise the selected weights/data
checksums are frozen, then the test compares v3 to v2 and reports no-history and
shuffled-history ablations. Metrics average within user, then equally across
sources; a source with more users does not dominate. The activation rule is a
positive lower bound of the 95% paired-user nDCG improvement interval and at
least .005 absolute nDCG improvement. Bootstrap: 5,000 draws, stratified by source.
A failed criterion preserves the baseline and is reported without test tuning.

## Commands

```bash
conda activate tripmind
cd /home/lsx/code/TripMind
python scripts/optimize_personalization.py --device cuda:1
```

Add `--activate --live` to activate only after the statistical criterion, offline
joint trip tests, UI checks and paid Qwen/ORS UI checks pass. The launcher keeps
the tqdm carriage returns and writes timestamped logs/checkpoints. Reproduction
on this fixed test panel is not a new independent study; tune on validation only.

For the currently running experiment:

```bash
tail -f /home/lsx/code/TripMind/work/personalization_v3/train-sequence.log
# The runner proceeds to train-summary.log when sequence training finishes.
```

Results: `work/personalization_v3/frozen-selection.json`, `test-report.json`,
`joint-production.json`, `complete.json`. The tests remain category-level offline
recommendation evidence, not a claim about real travel satisfaction.

## Completed results (2026-12-01 review)

Both candidates completed three epochs. Validation selected the sequence model's
second-epoch checkpoint. Its epoch-three validation nDCG fell, so the last weights
were not deployed. On the full 900-context validation panel (equal-source,
user-macro), v2 scored 0.8567, sequence 0.8620 and summary 0.8590. The summary
representation was therefore not selected.

The frozen 400-user / 2,103-context test compared both models on identical rows:

| Metric | v2 | selected v3 | Difference |
|---|---:|---:|---:|
| Pairwise accuracy | 83.52% | 85.57% | +2.05 percentage points |
| Hit@1 | 65.33% | 68.75% | +3.42 percentage points |
| nDCG | 0.8404 | 0.8576 | +0.0172 |

The nDCG difference's 95% paired-user interval is [0.0099, 0.0249], passing the
predeclared positive-lower-bound and minimum .005 improvement criterion. Source
point estimates improved for NYC (0.8514 -> 0.8696), TKY (0.8587 -> 0.8711), and
CA (0.8112 -> 0.8322); this does not assert separate significance for each source.

For the same v3 weights, no-history nDCG was 0.8364, versus 0.8576 with correct
history: +0.0212 [0.0137, 0.0287]. Shuffled-history nDCG was 0.8206; correct-minus-
shuffled difference +0.0371 [0.0288, 0.0455]. The historical ablations support the
benefit of correct history on this panel.

These numbers use a new panel and equal-source weighting. Compare v2 and v3
within this table, rather than comparing them directly to older report scores.
The panel is parameter-unseen for both models, with the provenance caveat above;
it is not an external user study.

All 20 joint-trip production cases, HTTP plan/replan/summary checks and the real
Qwen/ORS UI check passed. The live two-person Shanghai-Hangzhou round trip had a
planned total of CNY 852.44, realtime status `ok` and nine road-grounded legs.
The known-POI history sensitivity test also passed.

Deployment: `checkpoints/tripmind-preference-personalized-v3`; the Gradio service
was restarted on `127.0.0.1:7861` and returned HTTP 200. The full report remains
`work/personalization_v3/test-report.json`, with selection and source-level details.
