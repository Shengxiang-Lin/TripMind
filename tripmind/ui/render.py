"""Render itinerary results without depending on Gradio or service globals."""
from __future__ import annotations

import html

from tripmind.map_view import wrap_itinerary
from tripmind.service import minute_str
from tripmind.ui.images import image_data

PRICE_FOOTNOTE = "门票来自 ChinaTravel-Sandbox 静态快照或演示价覆盖；0 表示免费或未提供，请以景区官方为准。"


def ticket_price_text(amount, currency):
    prefix = "¥" if currency == "CNY" else f"{currency} "
    return f"{prefix}{amount:g}"


def preference_label(item):
    label = f"偏好 {item.score:.2f}"
    reasons = dict(reason.split(":", 1) for reason in item.reasons if ":" in reason)
    try:
        learned = float(reasons["learned_preference_normalized"])
        label += f" · 模型 {learned:.2f}"
        if "heuristic_blend" in reasons:
            label += f" · 规则权重 {float(reasons['heuristic_blend']):.0%}"
    except (KeyError, ValueError):
        pass
    return label


def render_itinerary_html(itinerary, route_provider=None):
    """Render itinerary and map without changing the API's four outputs."""
    body = render_itinerary_cards(itinerary)
    try:
        return wrap_itinerary(body, itinerary, route_provider=route_provider)
    except Exception:
        # Map data/rendering must never prevent the actual travel plan from displaying.
        return body + '<p class="tm-helper-text">地图暂不可用，文字行程不受影响。</p>'


def render_itinerary_cards(itinerary):
    """Render either attraction-only or joint itinerary cards."""
    if itinerary.planning_scope == "joint":
        from tripmind.trip_report import joint_html
        return joint_html(itinerary, image_for_poi=image_data)

    p = itinerary.profile
    total_places = sum(len(day.items) for day in itinerary.days)
    total_distance = sum(day.travel_distance_km for day in itinerary.days)

    def safe(value):
        return html.escape(str(value or ""))

    def time_text(value):
        return f"{value // 60:02d}:{value % 60:02d}"

    location = f"{p.city}, {p.country}" if p.country else p.city

    parts = [
        '<div class="tm-itinerary">',
        '<div class="tm-itinerary-hero">',
        '<div class="tm-itinerary-eyebrow">个性化行程 · '
        f'<span class="tm-ranker-badge">{safe(itinerary.personalization_status)}</span></div>',
        f'<h2>{safe(location)}</h2>',
        f'<p>{p.days} 天旅行计划</p>',
        '</div>',
        '<div class="tm-itinerary-stats">',
        f'<div class="tm-stat"><strong>{total_places}</strong><span>景点</span></div>',
        f'<div class="tm-stat"><strong>{len(itinerary.days)}</strong><span>旅行天数</span></div>',
        f'<div class="tm-stat"><strong>{total_distance:.1f} km</strong><span>市内路程</span></div>',
        f'<div class="tm-stat"><strong>{safe(ticket_price_text(itinerary.total_estimated_cost, p.currency))}*</strong><span>门票费用</span></div>',
        '</div>',
    ]

    if p.start_date:
        parts.append(
            f'<div class="tm-itinerary-date">出发日期：{safe(p.start_date)}</div>'
        )

    if itinerary.warnings:
        parts.append(
            '<div class="tm-friendly-notice">'
            '部分规划条件可能影响景点选择。'
            '出发前请核实开放时间及票价。'
            '</div>'
        )

    for day in itinerary.days:
        parts.extend([
            f'<section class="tm-day-card" data-tm-day="{day.day}">',
            '<div class="tm-day-heading">',
            f'<span class="tm-day-number">DAY {day.day:02d}</span>',
            '<span class="tm-day-label">当日行程</span>',
            '</div>',
        ])

        if not day.items:
            parts.append(
                '<div class="tm-empty-state">'
                '当日暂无可行景点。'
                '请调整偏好或预算。'
                '</div>'
            )
            parts.append('</section>')
            continue

        parts.append('<div class="tm-timeline">')

        for event_index, item in enumerate(day.items, 1):
            poi = item.poi
            image_src = image_data(poi)
            tags = " · ".join(safe(tag) for tag in (poi.tags or [])[:4])
            duration = max(0, item.end_min - item.start_min)

            if item.travel_from_previous:
                leg = item.travel_from_previous
                parts.append(
                    '<div class="tm-route-info">'
                    f'<span class="tm-route-mode">{safe(leg.mode)}</span>'
                    f'<span class="tm-route-distance">{leg.distance_km:.1f} km</span>'
                    f'<span class="tm-route-duration">{leg.duration_min} 分钟 · {"路网查询" if leg.grounded else "距离估算"}</span>'
                    '</div>'
                )

            parts.append('<div class="tm-timeline-item">')
            parts.append(
                f'<div class="tm-timeline-marker"><span>{event_index}</span></div>'
            )
            parts.append(f'<article class="tm-poi-card" data-tm-map-key="d{day.day}-e{event_index}">')
            parts.append('<div class="tm-poi-content">')

            # Visit time and duration are separate elements for consistent spacing.
            parts.append(
                '<div class="tm-poi-time">'
                f'<span class="tm-time-range">'
                f'{time_text(item.start_min)} – {time_text(item.end_min)}'
                '</span>'
                f'<span class="tm-time-duration">'
                f'{duration // 60}h {duration % 60:02d}m'
                '</span>'
                '</div>'
            )

            # Place name first; show the image immediately underneath it only if available.
            parts.append(f'<h3>{safe(poi.name)}</h3>')
            if image_src:
                parts.append(
                    f'<img class="tm-poi-image" src="{image_src}" '
                    f'alt="{safe(poi.name)}" loading="lazy">'
                )

            parts.append(
                f'<div class="tm-poi-category">{safe(poi.category)}</div>'
            )

            if poi.description:
                parts.append(
                    f'<p class="tm-poi-description">'
                    f'{safe(poi.description)}</p>'
                )

            parts.append(
                '<div class="tm-poi-meta">'
                f'<span class="tm-poi-price">{safe(ticket_price_text(poi.ticket_price, poi.currency))}*</span>'
                f'<span class="tm-poi-score">{preference_label(item)}</span>'
                '</div>'
            )

            if tags:
                parts.append(f'<div class="tm-poi-tags">{tags}</div>')

            parts.append('</div>')  # tm-poi-content
            parts.append('</article>')
            parts.append('</div>')  # tm-timeline-item


        parts.append('</div>')  # tm-timeline
        parts.append(
            '<div class="tm-day-summary">'
            '<span>当日交通距离</span>'
            f'<strong>{day.travel_distance_km:.1f} km</strong>'
            '<span>预计交通耗时</span>'
            f'<strong>{day.travel_duration_min} 分钟</strong>'
            '</div>'
        )
        parts.append('</section>')

    parts.append(f'<p class="tm-helper-text">* {safe(PRICE_FOOTNOTE)}</p>')
    parts.append('</div>')
    return "".join(parts)


def summarize_ai_itinerary(itinerary):
    if itinerary.planning_scope == "joint":
        from tripmind.trip_report import joint_markdown
        return joint_markdown(itinerary)
    lines = [f"**排序器**：{itinerary.personalization_status}"]
    for day in itinerary.days:
        lines.extend(("", f"**第 {day.day} 天**"))
        if not day.items:
            lines.append("- 暂无符合条件的景点。")
        for item in day.items:
            poi = item.poi
            lines.append(
                f"- {minute_str(item.start_min)}–{minute_str(item.end_min)} "
                f"{poi.name}（{poi.category}）· {ticket_price_text(poi.ticket_price, poi.currency)}\\* "
                f"· 偏好 {item.score:.2f}"
            )
    total = ticket_price_text(itinerary.total_estimated_cost, itinerary.profile.currency)
    lines.extend(("", f"**门票合计**：{total}\\*", "", f"\\* {PRICE_FOOTNOTE}"))
    return "\n".join(lines)
