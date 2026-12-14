# Architecture

[← Project overview](../README.md)

TripMind separates learned preference estimation from deterministic itinerary feasibility.

![TripMind architecture: offline preference learning and online constraint planning](picture/architecture.png)

The offline model provides category-level scores; the online system combines those scores with POI attributes, knowledge retrieval and dynamic context before planning. See [Interactive Demo](DEMO.md) for the actual interface.

## Offline preference learning

`training/prepare_data.py` builds source-user-disjoint contexts from GenUP: one observed next-POI category and nineteen distinct negative category texts. `training/train.py` trains rank-8 LoRA and a scalar head over the last valid-token representation of Qwen2.5-0.5B-Instruct with pairwise logistic loss. Profile/history dropout supports missing user information.

## Online recommendation

1. `tripmind/service.py` normalizes the request, selects city POIs and excludes user-selected IDs.
2. `tripmind/retrieval.py` retrieves up to five city-filtered knowledge documents, using TF-IDF for production data and lexical matching for the bundled demo.
3. `tripmind/preference_model.py` scores profile, history and category. Identical prompts are evaluated once. Known history names can map to categories when checkpoint normalization is enabled.
4. `tripmind/recommender.py` normalizes scores within the candidate pool (z-score then sigmoid, 0.5 for constant scores). Default fusion is 85% learned and 15% heuristic, with an additional age-rule adjustment. The heuristic uses concrete attraction attributes and retrieved knowledge. Scores are relative, not calibrated probabilities.
5. `tripmind/realtime.py` supplies optional search signals after initial ranking. These adjust scores and can block attractions.

## Constraint planning

`tripmind/joint_planner.py` separates request validation, attraction/restaurant candidate selection, lodging/direct-transport selection and bounded combination search. It enumerates bounded lodging/direct-transport combinations and attempts them in estimated-cost order. It greedily chooses feasible attractions and restaurants while respecting opening times, meal windows, transfer buffers and remaining budget. Attraction utility subtracts a capped distance penalty. The first feasible combination is returned; global optimality is not claimed.

`tripmind/planner.py` provides attraction-only planning. Both planners use the route provider interface in `tripmind/map_provider.py`. ORS provides road-network distances and times; the fallback estimates them. Hotel, restaurant, and intercity service prices are snapshots. Live inventory, booking, currency conversion and multi-destination tours are not implemented.

## Presentation

`app.py` initializes the application and exposes plan, replan and text-summary callbacks. `tripmind/ui/forms.py` shares form normalization across callbacks; `tripmind/ui/layout.py` owns the Gradio component tree, API wiring and launch styles. `tripmind/ui/images.py` handles local image matching and attribution, while `tripmind/ui/render.py` renders attraction-only trips and text summaries. `tripmind/trip_report.py` renders joint trips; `tripmind/map_view.py` produces map payloads. CSS and Leaflet interactions are under `styles/`. User exclusions trigger another ranking and planning request, not online model updates.

## Reproducibility

`scripts/build_data.py` builds versioned, validated travel bundles with a manifest and atomic pointer. `configs/preference_split.json` fixes ranking context identities and expected shard hashes. See [Data](DATA.md), [Training](TRAINING.md), [Evaluation](EVALUATION.md).

## Shared utilities

Geographic distances and reach estimates are defined in `tripmind/geo.py`, with explicit metre and kilometre units. Realtime name matching is shared by ranking and both planners via `tripmind/text.py`. Clock parsing and display use `tripmind/time_utils.py`.
