"""Shared itinerary output for CLI, reports and the Gradio page."""
from __future__ import annotations
import html
from .time_utils import format_clock, format_minutes
from .models import Itinerary, RealtimeSignal
from typing import List

LABELS={'tickets':'门票','meals':'餐饮','accommodation':'住宿','intercity':'城际交通','local_transport':'市内交通估算'}
KINDS={'attraction':'游玩','meal':'用餐','hotel_checkin':'入住','hotel_return':'返回酒店','checkout':'退房',
       'intercity':'城际交通','arrival_buffer':'到达准备','boarding_buffer':'候车/值机','terminal_transfer':'前往车站/机场'}
MEALS={'breakfast':'早餐','lunch':'午餐','dinner':'晚餐'}

def joint_markdown(itinerary):
    p=itinerary.profile
    lines=[f'# {p.origin_city+" → " if p.origin_city else ""}{p.city} · {p.days}天完整行程',
        f'人数：{p.party_size} · 房间：{p.rooms} · 排序器：{itinerary.personalization_status}',
        f'总预算：CNY {p.budget:.2f} · 计划总支出：CNY {itinerary.total_estimated_cost:.2f}', '',
        '| 费用项 | 金额 CNY |','|---|---:|']
    lines.extend(f'| {LABELS[k]} | {v:.2f} |' for k,v in itinerary.cost_breakdown.items())
    if itinerary.accommodation:
        h=itinerary.accommodation;lines.extend(['',f'住宿：{h["name"]}，{h["rooms"]}间 × {h["nights"]}晚 × CNY {h["price_per_room_night"]:.2f}'])
    for day in itinerary.days:
        lines.extend(['',f'## 第{day.day}天'])
        for event in day.activities:
            r=event.get('travel_from_previous')
            if r:lines.append(f'  接驳：{r["origin"]} → {r["destination"]}，{r["duration_min"]}分钟 / {r["distance_km"]:.1f}km（{"路网查询" if r["grounded"] else "估算"}，费用估算 CNY {event.get("local_transport_cost",0):.2f}）')
            kind=MEALS.get(event.get('meal'),KINDS.get(event['kind'],event['kind']))
            lines.append(f'- {format_clock(event["start_min"], next_day_label=True)}–{format_clock(event["end_min"], next_day_label=True)} **{kind}：{event["name"]}** · CNY {event["cost"]:.2f}')
    lines.extend(['','## 说明',*[f'- {x}' for x in itinerary.warnings]])
    if itinerary.knowledge_sources:
        lines.extend(['','## 知识来源'])
        for x in itinerary.knowledge_sources:
            url=x.get('source','')
            if url.startswith('https://'):lines.append(f'- {x.get("title","")}：{url}')
    return '\n'.join(lines)

def joint_html(itinerary, image_for_poi=None):
    """Render joint plans with the same visual language as attraction-only plans.

    The optional image callback keeps the report module independent of the UI.
    All prices and transport provenance still come from the structured plan.
    """
    escape = lambda value: html.escape(str(value), quote=True)
    p = itinerary.profile
    title = (p.origin_city + " → " if p.origin_city else "") + p.city
    total = itinerary.total_estimated_cost
    remaining = p.budget - total
    used = max(0, min(100, 100 * total / p.budget)) if p.budget > 0 else 0
    places = sum(len(day.items) for day in itinerary.days)
    parts = [
        '<div class="tm-itinerary tm-joint-itinerary">',
        '<header class="tm-itinerary-hero">',
        f'<div class="tm-itinerary-eyebrow">完整行程 · <span class="tm-ranker-badge">{escape(itinerary.personalization_status)}</span></div>',
        f'<h2>{escape(title)} · {p.days} 天</h2>',
        f'<p>{p.party_size} 人 · {p.rooms} 间房 · {escape(p.start_date or "日期未指定")}</p></header>',
        '<div class="tm-itinerary-stats">',
        f'<div class="tm-stat"><span>计划总支出</span><strong>¥{total:,.2f}</strong></div>',
        f'<div class="tm-stat"><span>剩余预算</span><strong>¥{remaining:,.2f}</strong></div>',
        f'<div class="tm-stat"><span>游览景点</span><strong>{places}</strong></div>',
        f'<div class="tm-stat"><span>旅行天数</span><strong>{len(itinerary.days)}</strong></div></div>',
        '<section class="tm-budget-card"><div class="tm-card-header"><h3>费用概览</h3>'
        f'<span>总预算 ¥{p.budget:,.2f} · 全部人数合计</span></div>',
        f'<div class="tm-budget-track" role="progressbar" aria-label="预算使用率" aria-valuenow="{used:.1f}" aria-valuemin="0" aria-valuemax="100"><div style="width:{used:.1f}%"></div></div>',
        f'<div class="tm-budget-note">预算使用率 {used:.1f}%</div><div class="tm-cost-grid">',
    ]
    for key, value in itinerary.cost_breakdown.items():
        parts.append(f'<div class="tm-cost-cell"><span>{escape(LABELS.get(key, key))}</span><strong>¥{value:,.2f}</strong></div>')
    parts.append('</div></section>')
    if itinerary.accommodation:
        h = itinerary.accommodation
        parts.append(
            '<section class="tm-stay-card"><div class="tm-kicker">住宿 · 静态数据</div>'
            f'<h3>{escape(h["name"])}</h3><p>{h["rooms"]} 间 × {h["nights"]} 晚 × ¥{h["price_per_room_night"]:.2f}</p></section>'
        )
    parts.append('<div class="tm-friendly-notice">酒店、餐饮与城际班次来自静态快照；市内交通费用为估算。请在出行前核实，不执行实时预订。</div>')
    for day in itinerary.days:
        parts.append(f'<section class="tm-day-card" data-tm-day="{day.day}"><div class="tm-day-heading"><span class="tm-day-number">DAY {day.day:02d}</span><span class="tm-day-label">第 {day.day} 天</span></div><div class="tm-timeline">')
        by_id = {item.poi.poi_id: item for item in day.items}
        attraction_number = 0
        for event_index, event in enumerate(day.activities, 1):
            r = event.get("travel_from_previous")
            if r:
                parts.append(
                    '<div class="tm-route-info">'
                    f'<span>{escape(r["origin"])} → {escape(r["destination"])}</span>'
                    f'<span>{r["duration_min"]} 分钟 · {r["distance_km"]:.1f} km</span>'
                    f'<span>{"路网查询" if r["grounded"] else "估算"} · ¥{event.get("local_transport_cost", 0):.2f}（估算）</span></div>'
                )
            kind = MEALS.get(event.get("meal"), KINDS.get(event["kind"], event["kind"]))
            item = by_id.get(event.get("poi_id")) if event["kind"] == "attraction" else None
            image = image_for_poi(item.poi) if item and image_for_poi else ""
            style = "attraction" if item else "meal" if event["kind"] == "meal" else "transport" if event["kind"] in {"intercity", "terminal_transfer", "arrival_buffer", "boarding_buffer"} else "stay"
            if event["kind"] == "attraction":
                attraction_number += 1
                symbol = str(attraction_number)
            else:
                symbol = "餐" if style == "meal" else "住" if style == "stay" else "站"
            parts.extend([
                f'<div class="tm-timeline-item"><div class="tm-timeline-marker"><span>{symbol}</span></div>',
                f'<article class="tm-event-card tm-event-{style}" data-tm-map-key="d{day.day}-e{event_index}"><div class="tm-event-body">',
                f'<div class="tm-event-top"><span class="tm-event-time">{format_clock(event["start_min"], next_day_label=True)}–{format_clock(event["end_min"], next_day_label=True)}</span><span class="tm-event-kind">{escape(kind)}</span></div>',
                f'<h4><strong>{escape(kind)} · {escape(event["name"])}</strong></h4>',
            ])
            if item:
                if item.poi.description:
                    parts.append(f'<p class="tm-event-description">{escape(item.poi.description)}</p>')
                parts.append(f'<div class="tm-event-meta"><span>偏好 {item.score:.2f}</span><strong>¥{event["cost"]:.2f}</strong></div>')
            else:
                parts.append(f'<div class="tm-event-meta"><strong>¥{event["cost"]:.2f}</strong></div>')
            parts.append('</div>')
            if image:
                parts.append(f'<img class="tm-event-image" src="{escape(image)}" alt="{escape(event["name"])}" loading="lazy">')
            parts.append('</article></div>')
        parts.append(f'</div><div class="tm-day-summary">当日市内交通 · {day.travel_distance_km:.1f} km · {day.travel_duration_min} 分钟</div></section>')
    if itinerary.realtime_signals:
        parts.append('<section class="tm-info-card"><h3>实时信息</h3><ul>')
        parts.extend(f'<li>{escape(x.subject)}：{escape(x.summary)}</li>' for x in itinerary.realtime_signals)
        parts.append('</ul></section>')
    parts.append('<details class="tm-info-card"><summary>价格来源与规划说明</summary><ul>')
    parts.extend(f'<li>{escape(x)}</li>' for x in itinerary.warnings)
    parts.append('</ul></details>')
    seen = set()
    for source in itinerary.knowledge_sources:
        url = source.get("source", "")
        if url.startswith("https://") and url not in seen:
            seen.add(url)
            parts.append(f'<p class="tm-source-link"><a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{escape(source.get("title", "Wikivoyage"))}</a></p>')
    return "".join(parts) + "</div>"


def _signal_markdown(signal: RealtimeSignal) -> str:
    hard = " · **hard constraint**" if signal.hard_constraint else ""
    return (
        f"- **{signal.kind}** · {signal.subject} · "
        f"{signal.confidence}{hard}: {signal.summary}"
    )


def itinerary_to_markdown(itinerary: Itinerary) -> str:
    if itinerary.planning_scope == "joint":
        return joint_markdown(itinerary)
    lines: List[str] = []
    p = itinerary.profile
    location = f"{p.city}, {p.country}" if p.country else p.city
    lines.append(f"# {location} · {p.days}-Day Personalized Itinerary")
    lines.append(
        f"Profile: **{p.travel_group}** · **{p.pace}** · interests: "
        + ", ".join(p.interests)
    )
    lines.append(f"Personalization: **{itinerary.personalization_status}**")
    if p.travel_history:
        lines.append(
            "Preference history: "
            + ", ".join(p.travel_history[:8])
            + (" …" if len(p.travel_history) > 8 else "")
        )
    if p.start_date:
        lines.append(f"Start date: **{p.start_date}**")
    lines.append(
        f"Budget: {p.currency} {p.budget:.0f} · currently planned ticket cost: "
        f"{p.currency} {itinerary.total_estimated_cost:.0f}"
    )
    lines.append("")

    if itinerary.warnings:
        lines.append("## Planning notices")
        lines.extend(f"- {warning}" for warning in itinerary.warnings)
        lines.append("")

    if itinerary.realtime_signals:
        lines.append("## Realtime context")
        lines.extend(_signal_markdown(s) for s in itinerary.realtime_signals)
        lines.append(
            "_Realtime web-search signals are planning context, not a substitute "
            "for official ticket/closure confirmation._"
        )
        lines.append("")

    used_grounded_route = False
    used_estimated_route = False
    for day in itinerary.days:
        lines.append(f"## Day {day.day}")
        if not day.items:
            lines.append("_No feasible POIs under current constraints._")
            continue
        for item in day.items:
            if item.travel_from_previous:
                leg = item.travel_from_previous
                used_grounded_route = used_grounded_route or leg.grounded
                used_estimated_route = used_estimated_route or not leg.grounded
                grounding = "grounded" if leg.grounded else "estimated"
                lines.append(
                    f"↳ {leg.mode}: **{leg.distance_km:.1f} km**, "
                    f"about **{leg.duration_min} min** "
                    f"({grounding}, {leg.source})"
                )
            reasons = ", ".join(item.poi.tags[:4])
            lines.append(
                f"- **{format_minutes(item.start_min)}–{format_minutes(item.end_min)}** "
                f"{item.poi.name} · {item.poi.currency} {item.poi.ticket_price:.0f} "
                f"· preference {item.score:.2f}  \n"
                f"  {item.poi.description}  \n"
                f"  _tags: {reasons}_"
            )
        lines.append(
            f"\nDay travel: **{day.travel_distance_km:.1f} km / "
            f"{day.travel_duration_min} min**"
        )

    if itinerary.knowledge_sources:
        lines.append("\n## Static knowledge sources")
        seen_sources = set()
        for source in itinerary.knowledge_sources:
            url = source["source"]
            if url in seen_sources or not url.startswith("https://"):
                continue
            seen_sources.add(url)
            title = str(source.get("title", "Wikivoyage")).replace("[", "").replace("]", "")
            lines.append(f"- [{title}]({url}) · {source.get('license', '')}")
    lines.append("\n---")
    if used_estimated_route:
        lines.append(
            "> Some route legs are local estimates. Configure an ORS key and use "
            "walking/driving/cycling for road-network-grounded routes."
        )
    elif used_grounded_route:
        lines.append("> Route distances/times are grounded by openrouteservice.")
    else:
        lines.append("> No inter-POI route leg was needed for this plan.")

    if itinerary.realtime_status in {"disabled", "failed"}:
        lines.append(
            "> Realtime enrichment is currently disabled/unavailable. Configure a "
            "DashScope key to enable Alibaba Cloud web-search context."
        )
    elif itinerary.realtime_status == "ok" and not itinerary.realtime_signals:
        lines.append(
            "> Realtime lookup completed; no relevant current signals were returned."
        )
    return "\n".join(lines)
