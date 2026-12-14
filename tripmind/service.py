from __future__ import annotations

from dataclasses import replace
import json
from datetime import date
import math
from typing import Any, List, Mapping

from .config import get_config, resolve_project_path
from .bundle import resolve_runtime_data
from .processing.common import normalized
from .data import city_pois, load_pois
from .map_provider import FallbackMapProvider, LocalMapProvider, MapProvider
from .models import Itinerary, RealtimeSignal, UserProfile
from .planner import GreedyConstraintPlanner
from .retrieval import LocalKnowledgeRetriever, load_vector_retriever
from .realtime import (
    CachingRealtimeProvider,
    DashScopeRealtimeProvider,
    NullRealtimeProvider,
    RealtimeProvider,
)
from .recommender import (
    HeuristicPersonalizedRanker,
    LearnedPersonalizedRanker,
    RealtimeAdjustmentEngine,
)


def build_map_provider(config: Mapping[str, Any] | None = None) -> MapProvider:
    config = dict(config or get_config())
    mode = str(config.get("providers", {}).get("route", "auto")).strip().lower()
    ors = config.get("ors", {})
    api_key = str(ors.get("api_key", "")).strip()

    if mode in {"auto", "ors"} and api_key:
        from .integrations.openrouteservice import OpenRouteServiceProvider

        provider = OpenRouteServiceProvider(
            api_key=api_key,
            base_url=ors.get("base_url"),
            timeout=float(ors.get("timeout_seconds", 15)),
            config=config,
        )
        return FallbackMapProvider(provider, LocalMapProvider())
    if mode == "ors":
        raise RuntimeError(
            "providers.route=ors but no ORS key is configured. "
            "Set ors.api_key in configs/config.local.yaml or ORS_API_KEY."
        )
    return LocalMapProvider()


def build_realtime_provider(
    config: Mapping[str, Any] | None = None,
) -> RealtimeProvider:
    config = dict(config or get_config())
    mode = str(config.get("providers", {}).get("realtime", "auto")).strip().lower()
    dashscope = config.get("dashscope", {})
    api_key = str(dashscope.get("api_key", "")).strip()

    if mode in {"auto", "dashscope"} and api_key:
        provider = DashScopeRealtimeProvider(config=config)
        ttl = int(config.get("realtime", {}).get("ttl_seconds", 3600))
        return CachingRealtimeProvider(provider, ttl_seconds=ttl)
    if mode == "dashscope":
        raise RuntimeError(
            "providers.realtime=dashscope but no DashScope key is configured. "
            "Set dashscope.api_key in configs/config.local.yaml or DASHSCOPE_API_KEY."
        )
    return NullRealtimeProvider()


def build_personalized_ranker(
    config: Mapping[str, Any] | None = None,
):
    """Build heuristic or GenUP-trained ranker without making torch mandatory."""
    config = dict(config or get_config())
    mode = str(config.get("providers", {}).get("preference", "auto")).strip().lower()
    if mode not in {"auto", "heuristic", "learned"}:
        raise ValueError("providers.preference must be auto, heuristic, or learned")

    if mode == "heuristic":
        return HeuristicPersonalizedRanker(), "heuristic", None

    model_cfg = config.get("preference_model", {})
    checkpoint = resolve_project_path(
        model_cfg.get("checkpoint", "models/preference")
    )
    config_file = checkpoint / "preference_config.json"

    if not config_file.is_file():
        if mode == "learned":
            raise FileNotFoundError(
                f"Learned preference checkpoint not found: {config_file}. "
                "Train it with python -m training.train."
            )
        return (
            HeuristicPersonalizedRanker(),
            "heuristic",
            f"Learned preference checkpoint not found; using heuristic ranker ({checkpoint}).",
        )

    try:
        ranker = LearnedPersonalizedRanker.from_checkpoint(
            checkpoint,
            device=str(model_cfg.get("device", "auto")),
            batch_size=int(model_cfg.get("inference_batch_size", 8)),
            max_length=(
                int(model_cfg["max_length"])
                if model_cfg.get("max_length") not in (None, "")
                else None
            ),
            history_char_limit=(
                int(model_cfg["history_char_limit"])
                if model_cfg.get("history_char_limit") not in (None, "")
                else None
            ),
            heuristic_blend=float(model_cfg.get("heuristic_blend", 0.15)),
        )
        return ranker, "learned-genup", None
    except Exception as exc:
        if mode == "learned":
            raise
        return (
            HeuristicPersonalizedRanker(),
            "heuristic",
            f"Learned preference model failed to load ({type(exc).__name__}); using heuristic ranker.",
        )


class TripMindService:
    def __init__(
        self,
        map_provider: MapProvider | None = None,
        realtime_provider: RealtimeProvider | None = None,
        config: Mapping[str, Any] | None = None,
    ):
        self.config = dict(config or get_config())
        data_cfg = resolve_runtime_data(self.config.get("data", {}))
        self.data_bundle_id = data_cfg.get("bundle_id")
        self.data_mode = "production" if self.data_bundle_id else "demo"
        aliases_file = data_cfg.get("city_aliases_file")
        self.city_registry = (
            json.loads(resolve_project_path(aliases_file).read_text(encoding="utf-8"))
            if aliases_file
            else {}
        )
        self.city_lookup = {
            normalized(alias): city
            for city, meta in self.city_registry.items()
            for alias in meta["aliases"]
        }

        poi_dir = resolve_project_path(data_cfg.get("poi_dir", "data/poi"))
        knowledge_file = resolve_project_path(
            data_cfg.get("knowledge_file", "data/knowledge/travel_knowledge.json")
        )

        self.pois = load_pois(poi_dir)
        if data_cfg.get("knowledge_index"):

            self.rag = load_vector_retriever(
                str(resolve_project_path(data_cfg["knowledge_index"]))
            )
        else:
            self.rag = LocalKnowledgeRetriever(knowledge_file)
        self.available_cities = sorted({p.city for p in self.pois})
        (
            self.ranker,
            self.personalization_status,
            self.personalization_notice,
        ) = build_personalized_ranker(self.config)
        if hasattr(self.ranker,"scorer") and hasattr(self.ranker.scorer,"history_aliases"):
            aliases={}
            for poi in self.pois:
                for name in [poi.name,*poi.aliases]:aliases.setdefault(normalized(name),set()).add(poi.category)
            self.ranker.scorer.history_aliases={name:next(iter(values)) for name,values in aliases.items() if len(values)==1}
        self.preference_mode = str(
            self.config.get("providers", {}).get("preference", "auto")
        ).strip().lower()
        self.realtime_adjuster = RealtimeAdjustmentEngine()
        self.map = map_provider or build_map_provider(self.config)
        self.realtime = realtime_provider or build_realtime_provider(self.config)
        self.planner = GreedyConstraintPlanner(self.map)
        self.joint_planner = None
        if data_cfg.get("catalog_file"):
            from .travel_catalog import load_travel_catalog
            from .joint_planner import UnifiedTripPlanner
            self.joint_planner = UnifiedTripPlanner(self.map, load_travel_catalog(data_cfg["catalog_file"]))

    def plan(
        self, profile: UserProfile, exclude_poi_ids: set[str] | None = None
    ) -> Itinerary:
        city = self.city_lookup.get(normalized(profile.city), profile.city)
        country = (
            "China"
            if normalized(profile.country)
            in {"china", "中国", "中华人民共和国", "prc", ""}
            else profile.country
        )
        origin = self.city_lookup.get(normalized(profile.origin_city), profile.origin_city.strip())
        profile = replace(profile, city=city, country=country, origin_city=origin)
        if profile.include_essentials:
            if self.joint_planner is None:
                raise ValueError("完整规划需要已处理的数据包，请执行 python -m scripts.build_data。")
            for value in [profile.party_size, profile.rooms]:
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError("人数和房间数必须为正整数。")
            if profile.intercity_mode not in {"auto", "train", "flight"}:
                raise ValueError("跨城方式必须为 auto/train/flight。")
        if isinstance(profile.days, bool) or not isinstance(profile.days, int) or profile.days < 1:
            raise ValueError("Trip days must be a positive integer.")
        if not math.isfinite(profile.budget) or profile.budget < 0:
            raise ValueError("Budget must be a finite nonnegative number.")
        if profile.start_date:
            date.fromisoformat(profile.start_date)
        candidates = city_pois(self.pois, profile.city, profile.country)
        if not candidates:
            raise ValueError(
                f"No POIs available for city={profile.city!r}, "
                f"country={profile.country!r} in the current local dataset."
            )

        excluded = set(exclude_poi_ids or ())
        candidates = [poi for poi in candidates if poi.poi_id not in excluded]
        if not candidates:
            raise ValueError("排除后没有可用的候选 POI，请取消部分勾选后重新规划。")

        if any(poi.currency != profile.currency for poi in candidates):
            raise ValueError(
                "Budget currency must match the POI currency; "
                "exchange-rate conversion is not configured."
            )
        documents = self.rag.retrieve_documents(profile, top_k=5)
        knowledge = [doc["text"] for doc in documents]
        knowledge_sources = [
            {
                k: doc.get(k)
                for k in ["doc_id", "title", "source", "license", "language", "score", "city"]
            }
            for doc in documents
            if doc.get("source")
        ]

        warnings: list[str] = []
        if self.personalization_notice:
            warnings.append(self.personalization_notice)
        personalization_status = self.personalization_status
        try:
            ranked = self.ranker.rank(profile, candidates, knowledge)
        except Exception as exc:
            if self.preference_mode != "auto" or personalization_status != "learned-genup":
                raise
            ranked = HeuristicPersonalizedRanker().rank(profile, candidates, knowledge)
            personalization_status = "heuristic-fallback"
            warnings.append(
                f"Learned preference scoring failed ({type(exc).__name__}); "
                "this request used the heuristic ranker."
            )

        realtime_candidates = [x.poi for x in ranked[: min(12, len(ranked))]]
        realtime_errors: list[str] = []
        try:
            signals = self.realtime.fetch(profile, realtime_candidates)
            realtime_errors.extend(getattr(self.realtime, "last_errors", []))
        except Exception as exc:
            signals = []
            realtime_errors.append(f"Realtime lookup failed ({type(exc).__name__}).")
        warnings.extend(realtime_errors)
        if isinstance(self.realtime, NullRealtimeProvider):
            realtime_status = "disabled"
        elif realtime_errors:
            realtime_status = "partial" if signals else "failed"
        else:
            realtime_status = "ok"

        ranked = self.realtime_adjuster.apply(profile, ranked, signals)
        blocked = {
            signal.subject
            for signal in signals
            if signal.hard_constraint and signal.effect == "avoid"
        }

        joint = None
        if profile.include_essentials:
            joint = self.joint_planner.plan(profile, ranked, blocked_pois=blocked)
            days = joint.days
            warnings.extend(joint.warnings)
        else:
            days = self.planner.plan(profile, ranked, blocked_pois=blocked, all_pois=candidates)
        total_cost = round(sum(day.estimated_cost for day in days), 2)
        if isinstance(self.map, FallbackMapProvider) and any(
            item.travel_from_previous and not item.travel_from_previous.grounded
            for day in days
            for item in day.items
        ):
            warnings.append(
                "Road routing was unavailable or unsupported; "
                "some travel legs use local estimates."
            )
        return Itinerary(
            profile=profile,
            days=days,
            total_estimated_cost=total_cost,
            retrieved_knowledge=knowledge,
            knowledge_sources=knowledge_sources,
            realtime_signals=signals,
            warnings=warnings,
            realtime_status=realtime_status,
            personalization_status=personalization_status,
            cost_breakdown=joint.costs if joint else {},
            accommodation=joint.hotel if joint else {},
            intercity=joint.intercity if joint else [],
            planning_scope="joint" if joint else "attractions",
        )
