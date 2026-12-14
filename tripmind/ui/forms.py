"""Shared request normalization for UI endpoints."""
from __future__ import annotations

import re

from tripmind.models import UserProfile


def history_items(value):
    return [x.strip() for x in re.split(r"[\n,;，；]+", value or "") if x.strip()]


def build_profile(
    country, city, start_date, days, budget, currency, age_group,
    travel_group, interests, pace, transport, travel_history, notes,
    origin_city, party_size, rooms, intercity_mode, return_trip,
    include_essentials,
):
    """Normalize the shared form for both planning and text-summary requests."""
    return UserProfile(
        country=(country or "China").strip(),
        city=city.strip() or "杭州",
        start_date=start_date.strip() or None,
        days=int(days),
        budget=float(budget),
        currency=currency,
        age_group=age_group,
        travel_group=travel_group,
        interests=interests or ["culture"],
        pace=pace,
        transport_preference=transport,
        travel_history=history_items(travel_history),
        special_preferences=[x.strip() for x in notes.split(",") if x.strip()],
        origin_city=origin_city.strip(),
        party_size=int(party_size),
        rooms=int(rooms),
        intercity_mode=intercity_mode,
        return_trip=return_trip,
        include_essentials=include_essentials,
    )
