# Data

[← Project overview](../README.md)

## Download and prepare data

```bash
.venv/bin/python -m scripts.download_data --source all --languages zh en
.venv/bin/python -m scripts.download_model
.venv/bin/python -m scripts.build_data --languages zh en
.venv/bin/python -m training.prepare_data --ablations
```

| Source | Raw location | Purpose |
|---|---|---|
| ChinaTravel-Sandbox | `data/raw/chinatravel-sandbox/` | POIs, hotels, restaurants, and transport records |
| Wikivoyage, Chinese and English | `data/raw/wikivoyage/{zh,en}/` | Local travel knowledge |
| GenUP FourSquare NYC | `data/raw/genup-nyc/` | Preference supervision |
| GenUP FourSquare Tokyo | `data/raw/genup-tky/` | Preference supervision |
| GenUP Gowalla California | `data/raw/genup-ca/` | Preference supervision |

Downloads display Hugging Face or byte-based tqdm progress. `download_model` retrieves the public Qwen backbone only; it does not retrieve the project-trained adapters. A new installation must transfer the maintained inference checkpoint or train and evaluate its own.

Travel builds require only ChinaTravel-Sandbox and Wikivoyage; the former natural-language request corpus is not used in preference training or itinerary planning. Existing validated bundles remain usable. Travel builds are versioned under `data/processed/production/runs/`; a successful build atomically updates `data/processed/production/current.json`. Preference preparation writes `data/processed/preference/` directly from the raw GenUP sources. It verifies existing shards instead of overwriting them. Frozen context IDs and expected shard hashes are recorded in `configs/preference_split.json`; incompatible raw revisions fail verification.

The optional `--ablations` flag creates `data/processed/ablations/no_history/` and `data/processed/ablations/no_profile/`. Both retain the same twenty candidates and context identities as the full-input dataset.

## Preference-learning protocol

Each context contains the original next-POI category as the positive and nineteen distinct negative category texts. Negatives are sampled uniformly over eligible categories, then uniformly over unobserved POIs within the sampled category. Sampling excludes the user's full raw observed-POI union and the positive category. Candidate POI IDs are unique. Unobserved POIs are sampled alternatives, not verified dislikes.

The fixed cohort contains 4,500 training, 900 validation, and 2,103 test contexts. Users are disjoint across splits within each source; the test cohort includes 400 source-scoped users. Profile text is compacted during preparation. Model prompts exclude dataset-local POI IDs and the answer label.

## Data sources

- [ChinaTravel-Sandbox](https://huggingface.co/datasets/LAMDA-NeSy/ChinaTravel-Sandbox).
- GenUP: [NYC](https://huggingface.co/datasets/w11wo/FourSquare-NYC-POI), [Tokyo](https://huggingface.co/datasets/w11wo/FourSquare-TKY-POI), [California](https://huggingface.co/datasets/w11wo/Gowalla-CA-POI).
- [Wikivoyage dumps](https://dumps.wikimedia.org/).

GenUP profiles are behavior-derived, not independently verified demographics. Follow original dataset/model/image terms; preserve source attribution. Static catalog prices and schedules do not represent live availability.

## Image assets

Static POI images and their [attribution manifest](../assets/poi_image_map.json) are tracked under `assets/`, independently of generated `data/processed/` bundles. See [Image Credits](IMAGE_CREDITS.md) for the collection, individual licenses, source links and maintenance requirements.
