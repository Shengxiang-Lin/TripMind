<div align="center">

# TripMind

**Personalized Travel Recommendation & Itinerary Planning**

Learn what travelers prefer. Plan what is feasible.

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Model-Qwen2.5--0.5B-615CED" alt="Qwen2.5-0.5B">
  <img src="https://img.shields.io/badge/Training-LoRA%20%2B%20BPR-347A72" alt="LoRA + BPR">
  <img src="https://img.shields.io/badge/UI-Gradio%20%2B%20Leaflet-EF8B32" alt="Gradio + Leaflet">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
  <a href="https://github.com/Shengxiang-Lin/TripMind/actions/workflows/ci.yml"><img src="https://github.com/Shengxiang-Lin/TripMind/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

</div>

TripMind is a personalized travel recommendation and itinerary-planning project. It combines a lightweight preference model, retrieval-grounded travel knowledge, optional external tools and deterministic constraint planning to turn travel requests into interactive day-by-day itineraries.

## 🖥️ Demo

<div align="center">
  <img src="docs/picture/itinerary-map.png" alt="TripMind itinerary overview with cost breakdown and interactive Leaflet map" width="95%">
  <br>
  <sub>Actual TripMind interface — a two-day Shanghai–Hangzhou trip.</sub>
</div>

Configure your travel preferences, explore daily itineraries on the map, and exclude unwanted POIs to replan. The captured demonstration uses the heuristic fallback; learned-model results are reported separately below.

**[View the full interactive demo →](docs/DEMO.md)**

## ✨ Key Features

- **Personalized recommendation:** learns category-level preferences from GenUP user profiles and visit histories, then combines them with attraction attributes.
- **Budget-aware planning:** schedules attractions, meals, accommodation and direct intercity transport under time and budget constraints.
- **Knowledge and tools:** uses local Wikivoyage retrieval, optional DashScope search, and OpenRouteService road routing.
- **Interactive travel workspace:** Gradio interface with attraction images, budget breakdowns, a Leaflet map, and POI exclusion/replanning.
- **Reproducible experiments:** fixed user-disjoint cohorts, LoRA training with recovery, input ablations and source-balanced evaluation.

## 🏗️ Architecture

<div align="center">
  <img src="docs/picture/architecture.png" alt="TripMind offline preference learning and online constraint planning architecture" width="100%">
</div>

**Offline:** GenUP behavior data → cross-category pairwise supervision → Qwen with LoRA and a scalar scoring head.

**Online:** city-specific POI retrieval → hybrid preference ranking → realtime adjustment → joint itinerary planning → interactive presentation.

The learned scorer operates on **POI categories**, not individual attractions. The planner handles feasibility separately. Food, hotel and intercity prices come from source snapshots rather than live availability or booking APIs. See [Architecture](docs/ARCHITECTURE.md) for details.

## 🚀 Quick Start

Use Linux and Python 3.11. Run commands from the repository root.

### 1. Installation

```bash
git clone https://github.com/Shengxiang-Lin/TripMind.git
cd TripMind
conda create -n tripmind python=3.11 -y
conda activate tripmind
bash scripts/setup.sh
```

The default setup targets CUDA 12.8. For CPU-only machines, run `TRIPMIND_TORCH_VARIANT=cpu bash scripts/setup.sh` instead. See [Installation & Configuration](docs/INSTALLATION.md) for optional API keys.

### 2. Prepare travel data (optional for the demo)

```bash
.venv/bin/python -m scripts.download_data --source core --languages zh en
.venv/bin/python -m scripts.build_data --languages zh en
```

Skip this step for the bundled Hangzhou attraction-only demo, or if you already have a validated production bundle. The UI automatically selects an appropriate planning mode. See [Bundled demo](docs/INSTALLATION.md#bundled-demo) for explicit offline settings.

### 3. Start the application

```bash
.venv/bin/python -m scripts.run --device cpu --port 7861
```

Open **http://127.0.0.1:7861**. Try a two-day Hangzhou trip with a CNY 1,500 budget, two travelers and interests in photography and culture. Exclude an attraction to replan.

The default auto ranker loads `models/preference/` if available; otherwise it uses the heuristic baseline. Trained project weights are not included in Git. Follow [Training](docs/TRAINING.md) to prepare and train a model, or transfer an existing inference checkpoint. For SSH forwarding, background operation and optional road geometry, see [Deployment](docs/DEPLOYMENT.md).

## 📊 Results

Maintained GenUP sampled category-ranking results (20 candidates; 2,103 test contexts; 400 source-scoped users):

| Model input | HR@1 | HR@5 | NDCG@5 | MRR@5 |
|---|---:|---:|---:|---:|
| Full | **0.65007** | **0.92174** | **0.79941** | **0.75827** |
| Without history | 0.63115 | 0.90750 | 0.78491 | 0.74352 |
| Without profile | 0.50826 | 0.81986 | 0.67350 | 0.62486 |

These single-seed, user-macro, equal-source results measure sampled category ranking, not full-catalog POI retrieval or travel satisfaction. See [Experimental Results](docs/RESULTS.md) for all metrics, confidence intervals and limitations.

## 📁 Project Structure

```text
TripMind/
├── app.py           # Gradio UI and interaction
├── tripmind/        # Recommendation, retrieval, providers and planning
│   ├── integrations/ # External service clients
│   ├── processing/   # Data normalization and indexing
│   └── ui/           # Form, layout, image and rendering modules
├── training/       # Frozen-cohort preparation and LoRA training
├── evaluation/     # Ranking evaluation and application checks
├── scripts/        # Setup, downloads, experiments and deployment
├── configs/        # Defaults and fixed cohort specification
├── tests/          # Regression tests
├── styles/         # Interface styles and map interaction
├── assets/         # Attraction images and metadata
├── data/           # Bundled demo and local datasets
├── models/         # Local backbone and checkpoints
├── reports/        # Generated experiment artifacts
└── docs/           # User and developer documentation
    └── picture/    # Architecture and demo figures
```

## 📚 Documentation

| Guide | Description |
|---|---|
| [Installation & Configuration](docs/INSTALLATION.md) | Dependencies, credentials and demo mode |
| [Interactive Demo](docs/DEMO.md) | Actual screenshots, daily schedules, maps and POI controls |
| [Architecture](docs/ARCHITECTURE.md) | Preference model, retrieval, ranking and planning |
| [Data](docs/DATA.md) | Datasets, preprocessing and frozen splits |
| [Image Credits](docs/IMAGE_CREDITS.md) | Photograph sources and individual licenses |
| [Training](docs/TRAINING.md) | LoRA training, ablations and recovery |
| [Evaluation](docs/EVALUATION.md) | Metrics, reports and functional validation |
| [Experimental Results](docs/RESULTS.md) | Maintained results and interpretation |
| [Deployment](docs/DEPLOYMENT.md) | Local/remote launch, maps and activation |
| [Development](docs/DEVELOPMENT.md) | Tests and contribution guidelines |

## License

TripMind code is released under the [MIT License](LICENSE). Third-party datasets, model weights and images retain their original licenses and attribution requirements; see [Data](docs/DATA.md) and [Image Credits](docs/IMAGE_CREDITS.md).

## 🙏 Acknowledgments

TripMind builds on [GenUP](https://github.com/w11wo/GenUP), [ChinaTravel](https://huggingface.co/datasets/LAMDA-NeSy/ChinaTravel), [ChinaTravel-Sandbox](https://huggingface.co/datasets/LAMDA-NeSy/ChinaTravel-Sandbox), [Wikivoyage](https://www.wikivoyage.org/), [Qwen](https://github.com/QwenLM/Qwen), [Gradio](https://www.gradio.app/), [Leaflet](https://leafletjs.com/), [OpenStreetMap](https://www.openstreetmap.org/), and [openrouteservice](https://openrouteservice.org/). Third-party resources retain their respective terms.

Questions and suggestions are welcome through [GitHub Issues](https://github.com/Shengxiang-Lin/TripMind/issues).
