"""Shared itinerary output for CLI, reports and the Gradio page."""
from __future__ import annotations
import html

LABELS={'tickets':'门票','meals':'餐饮','accommodation':'住宿','intercity':'城际交通','local_transport':'市内交通估算'}
KINDS={'attraction':'游玩','meal':'用餐','hotel_checkin':'入住','hotel_return':'返回酒店','checkout':'退房',
       'intercity':'城际交通','arrival_buffer':'到达准备','boarding_buffer':'候车/值机','terminal_transfer':'前往车站/机场'}
MEALS={'breakfast':'早餐','lunch':'午餐','dinner':'晚餐'}

def clock(value):
    prefix=f'次日+' if value>=1440 else ''
    return f'{prefix}{value//60%24:02d}:{value%60:02d}'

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
            lines.append(f'- {clock(event["start_min"])}–{clock(event["end_min"])} **{kind}：{event["name"]}** · CNY {event["cost"]:.2f}')
    lines.extend(['','## 说明',*[f'- {x}' for x in itinerary.warnings]])
    if itinerary.knowledge_sources:
        lines.extend(['','## 知识来源'])
        for x in itinerary.knowledge_sources:
            url=x.get('source','')
            if url.startswith('https://'):lines.append(f'- {x.get("title","")}：{url}')
    return '\n'.join(lines)

def joint_html(itinerary):
    escape=lambda value:html.escape(str(value),quote=True)
    p=itinerary.profile
    parts=['<div class="tm-joint-itinerary">',f'<h2>{escape(p.origin_city+" → " if p.origin_city else "")}{escape(p.city)} · {p.days}天完整行程</h2>',
        f'<p>{p.party_size}人 · {p.rooms}间房 · 排序器：<strong>{escape(itinerary.personalization_status)}</strong></p>',
        f'<p>总预算 ¥{p.budget:.2f} · 计划总支出 <strong>¥{itinerary.total_estimated_cost:.2f}</strong></p>',
        '<table style="width:100%;text-align:left"><tr><th>费用项</th><th>全部人数合计</th></tr>']
    for key,value in itinerary.cost_breakdown.items():parts.append(f'<tr><td>{LABELS[key]}</td><td>¥{value:.2f}</td></tr>')
    parts.append('</table>')
    if itinerary.accommodation:
        h=itinerary.accommodation
        parts.append(f'<p><strong>住宿：{escape(h["name"])}</strong><br>{h["rooms"]}间 × {h["nights"]}晚 × ¥{h["price_per_room_night"]:.2f}</p>')
    for day in itinerary.days:
        parts.append(f'<h3>第{day.day}天</h3>')
        for event in day.activities:
            r=event.get('travel_from_previous')
            if r:parts.append(f'<p style="color:#64748b">接驳：{escape(r["origin"])} → {escape(r["destination"])} · {r["duration_min"]}分钟 / {r["distance_km"]:.1f}km · {"路网查询" if r["grounded"] else "估算"} · 接驳费用估算 ¥{event.get("local_transport_cost",0):.2f}</p>')
            kind=MEALS.get(event.get('meal'),KINDS.get(event['kind'],event['kind']))
            parts.append(f'<div style="border-left:3px solid #60a5fa;padding:8px 14px;margin:8px 0"><small>{clock(event["start_min"])}–{clock(event["end_min"])}</small><br><strong>{kind} · {escape(event["name"])}</strong> · ¥{event["cost"]:.2f}</div>')
    if itinerary.realtime_signals:
        parts.append('<h3>实时信息</h3><ul>')
        for x in itinerary.realtime_signals:parts.append(f'<li>{escape(x.subject)}：{escape(x.summary)}</li>')
        parts.append('</ul>')
    parts.append('<details><summary>价格来源与规划说明</summary><ul>')
    parts.extend(f'<li>{escape(x)}</li>' for x in itinerary.warnings)
    parts.append('</ul></details>')
    seen=set()
    for source in itinerary.knowledge_sources:
        url=source.get('source','')
        if url.startswith('https://') and url not in seen:
            seen.add(url);parts.append(f'<p><a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{escape(source.get("title","Wikivoyage"))}</a></p>')
    return ''.join(parts)+'</div>'
