"""Safe, session-local Leaflet payloads for the existing itinerary HTML output.

Map geometry is presentation-only. No change to scheduled times or costs.
Directions are optional and bounded; matrix-based legs remain dashed schematics.
"""
from __future__ import annotations

import html
import json
import math
from types import SimpleNamespace


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _latlon(lat, lon):
    try:
        lat, lon = float(lat), float(lon)
    except (ValueError, TypeError):
        return None
    if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
        return [lat, lon]
    return None


def venue_location(venue):
    if venue is None:
        return None
    metadata = _get(venue, "source_metadata", {}) or {}
    # A city-center proxy is not a verified station location.
    if metadata.get("approximate_terminal"):
        return None
    coords = _latlon(_get(venue, "latitude"), _get(venue, "longitude"))
    if coords is None:
        return None
    return {"name": str(_get(venue, "name", "")), "lat": coords[0], "lon": coords[1],
            "category": str(_get(venue, "category", ""))}


def _position(location):
    if not location:
        return None
    return _latlon(location.get("lat"), location.get("lon"))


def _geometry(leg):
    if not _get(leg, "grounded", False):
        return None
    coords = _get(leg, "geometry")
    if not isinstance(coords, (list, tuple)) or len(coords) < 2:
        return None
    result = []
    for xy in coords:
        if not isinstance(xy, (list, tuple)) or len(xy) < 2:
            return None
        point = _latlon(xy[1], xy[0])  # ORS GeoJSON longitude, latitude.
        if point is None:
            return None
        result.append(point)
    return result


def _clock(minutes):
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def build_map_payload(itinerary, route_provider=None, max_directions=12):
    days = []
    requested = 0
    cache = {}
    colors = ["#0e8279", "#6b54bc", "#cf703b", "#2877b5", "#bd4d78"]
    profile = itinerary.profile

    def segment(origin, destination, leg):
        nonlocal requested
        a, b = _position(origin), _position(destination)
        if a is None or b is None or a == b or not leg:
            return None
        geometry = _geometry(leg)
        mode = _get(leg, "mode", profile.transport_preference)
        # Only ask for selected, already road-network-grounded legs. Never ask
        # for unsupported transit, estimated terminal or missing-coordinate legs.
        if geometry is None and route_provider is not None and _get(leg, "grounded", False):
            key = (tuple(a), tuple(b), mode)
            if key not in cache and requested < max(0, max_directions):
                requested += 1
                try:
                    x = SimpleNamespace(name=origin["name"], latitude=a[0], longitude=a[1])
                    y = SimpleNamespace(name=destination["name"], latitude=b[0], longitude=b[1])
                    cache[key] = _geometry(route_provider.route(x, y, mode))
                except Exception:
                    cache[key] = None
            geometry = cache.get(key)
        return {"points": geometry or [a, b], "road_geometry": geometry is not None,
                "distance_km": _get(leg, "distance_km"), "duration_min": _get(leg, "duration_min"),
                "matrix_grounded": bool(_get(leg, "grounded", False)),
                "origin": origin["name"], "destination": destination["name"]}

    for day in itinerary.days:
        markers, segments = [], []
        by_id = {item.poi.poi_id: item for item in day.items}
        poi_number = 0

        def marker(location, kind, index, begin, end, cost=None, score=None):
            nonlocal poi_number
            coords = _position(location)
            if coords is None:
                return
            if kind == "attraction":
                poi_number += 1
            symbol = str(poi_number) if kind == "attraction" else {"meal": "餐", "hotel": "住", "terminal": "站"}.get(kind, "·")
            markers.append({"key": f"d{day.day}-e{index}", "coords": coords,
                            "name": location["name"], "kind": kind, "symbol": symbol,
                            "time": f"{_clock(begin)}–{_clock(end)}", "cost": cost, "score": score})

        if itinerary.planning_scope == "joint":
            for index, event in enumerate(day.activities, 1):
                kind = event["kind"]
                item = by_id.get(event.get("poi_id"))
                location = event.get("location")
                if not location and item:
                    location = venue_location(item.poi)
                if not location and kind in {"hotel_checkin", "hotel_return", "checkout"}:
                    h = itinerary.accommodation
                    if h:
                        location = venue_location(h)
                map_kind = ("attraction" if kind == "attraction" else "meal" if kind == "meal"
                            else "hotel" if kind in {"hotel_checkin", "hotel_return", "checkout"}
                            else "terminal" if kind in {"terminal_transfer", "arrival_buffer"} else None)
                if map_kind:
                    marker(location, map_kind, index, event["start_min"], event["end_min"],
                           event.get("cost"), item.score if item else None)
                line = segment(event.get("route_origin"), location, event.get("travel_from_previous"))
                if line:
                    segments.append(line)
        else:
            previous = None
            for index, item in enumerate(day.items, 1):
                location = venue_location(item.poi)
                marker(location, "attraction", index, item.start_min, item.end_min,
                       item.poi.ticket_price, item.score)
                line = segment(previous, location, item.travel_from_previous)
                if line:
                    segments.append(line)
                previous = location
        days.append({"day": day.day, "color": colors[(day.day - 1) % len(colors)],
                     "markers": markers, "segments": segments})
    return {"city": profile.city, "currency": profile.currency, "days": days,
            "directions_requested": requested,
            "has_road_geometry": any(s["road_geometry"] for d in days for s in d["segments"]),
            "has_schematic": any(not s["road_geometry"] for d in days for s in d["segments"])}


def wrap_itinerary(body, itinerary, route_provider=None):
    payload = build_map_payload(itinerary, route_provider)
    encoded = html.escape(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")), quote=True)
    day_buttons = "".join(
        f'<button type="button" class="tm-map-day" data-map-day="{d["day"]}" aria-pressed="false">'
        f'<i style="background:{d["color"]}"></i>第 {d["day"]} 天</button>'
        for d in payload["days"] if d["markers"] or d["segments"]
    )
    return (
        '<div class="tm-plan-workspace"><div class="tm-plan-content">' + body + '</div>'
        '<aside class="tm-map-panel"><div class="tm-map-widget" data-tm-map="' + encoded + '">'
        '<div class="tm-map-heading"><div><span class="tm-kicker">EXPLORE YOUR ROUTE</span>'
        '<h3>旅行地图</h3></div><span class="tm-map-chip">OpenStreetMap</span></div>'
        '<div class="tm-map-filters"><button type="button" class="tm-map-day" data-map-day="all" aria-pressed="true">全部</button>'
        + day_buttons + '</div><div class="tm-map-canvas" role="region" aria-label="交互式旅行地图"></div>'
        '<div class="tm-map-status" aria-live="polite">正在加载地图…</div>'
        '<div class="tm-map-legend"><span>数字 景点</span><span>餐 餐厅</span><span>住 酒店</span><span>站 车站</span></div>'
        '<div class="tm-map-legend"><span>实线：道路几何</span><span>虚线：示意连线（非道路轨迹）</span></div>'
        '<p class="tm-map-note">点击标记查看活动；按天筛选。跨城班次不绘制为市内路线。缺失或近似坐标不标点。'
        ' 地图底图需浏览器联网，距离及费用以行程为准。</p>'
        '</div></aside></div>'
    )
