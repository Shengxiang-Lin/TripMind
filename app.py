from __future__ import annotations
from datetime import date
from pathlib import Path
import html,json
import os,re
import base64
import io
import inspect

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# 没有已激活的处理数据包时，自动使用项目自带的演示数据。
# 必须在导入并初始化 TripMindService 之前设置，避免启动阶段报错。
_active_bundle = PROJECT_ROOT / "data" / "processed" / "production" / "current.json"
if not _active_bundle.is_file():
    os.environ["TRIPMIND_USE_PROCESSED"] = "false"

from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()

import gradio as gr
from PIL import Image
from tripmind.data import city_pois
from tripmind.models import UserProfile
from tripmind.map_view import wrap_itinerary
from tripmind.service import TripMindService,itinerary_to_markdown,minute_str
service=TripMindService();INTERESTS=["photography","food","culture","history","nature","museum","architecture","night_view","shopping"]
PRICE_FOOTNOTE = "门票来自 ChinaTravel-Sandbox 静态快照或演示价覆盖；0 表示免费或未提供，请以景区官方为准。"


def ticket_price_text(amount, currency):
    prefix = "¥" if currency == "CNY" else f"{currency} "
    return f"{prefix}{amount:g}"

def load_poi_image_map():
    try:
        payload = json.loads((PROJECT_ROOT / "data/processed/images/poi_image_map.json").read_text(encoding="utf-8"))
        metadata = payload["images"]
        if not isinstance(metadata, dict):
            raise ValueError("Invalid image mapping")
        paths = {poi_id: item["local_path"] for poi_id, item in metadata.items()}
        return paths, metadata, ""
    except (OSError, ValueError, KeyError, TypeError):
        return {}, {}, "图片暂不可用：无法读取本地图片映射；文字行程仍可正常使用。"

POI_IMAGE_PATHS, POI_IMAGE_METADATA, IMAGE_MAP_WARNING = load_poi_image_map()

# 景点名称与图片映射名称的人工核对表
POI_IMAGE_ALIASES = {
    "西湖": "西湖风景名胜区",
    "灵隐寺": "灵隐寺",
    "河坊街": "清河坊街",
    "小河直街": "小河直街历史文化街区",
    "中国茶叶博物馆": "中国茶叶博物馆",
    "杭州动物园": "杭州动物园",
}


def find_poi_image(poi):
    """优先按 POI ID 查找，失败后按人工核对的景点名称查找。"""

    poi_id = getattr(poi, "poi_id", "")

    # 第一优先级：直接使用景点 ID
    if poi_id in POI_IMAGE_PATHS:
        return poi_id

    # 第二优先级：通过人工核对的名称匹配
    poi_name = getattr(poi, "name", "")
    target_name = POI_IMAGE_ALIASES.get(poi_name)

    if not target_name:
        return None

    for image_id, metadata in POI_IMAGE_METADATA.items():
        if (
            metadata.get("city") == "杭州"
            and metadata.get("name") == target_name
        ):
            return image_id

    return None

def itinerary_images(itinerary):
    gallery, credits, notices, seen = [], [], [], set()

    if IMAGE_MAP_WARNING:
        notices.append(IMAGE_MAP_WARNING)

    for day in itinerary.days:
        for item in day.items:
            poi = item.poi

            # 使用统一的图片匹配函数
            image_id = find_poi_image(poi)

            if not image_id or image_id in seen:
                continue

            seen.add(image_id)

            try:
                relative_path = Path(POI_IMAGE_PATHS[image_id])
                local_path = (PROJECT_ROOT / relative_path).resolve()

                if (
                    relative_path.is_absolute()
                    or not local_path.is_relative_to(PROJECT_ROOT)
                ):
                    raise ValueError("Image path must stay inside the project")

                with Image.open(local_path) as source:
                    picture = source.convert("RGB")

                metadata = POI_IMAGE_METADATA[image_id]
                author = metadata.get("author")
                license_name = metadata.get("license")

                caption = poi.name

                if author and license_name:
                    attribution = f"图片：{author} / {license_name}"
                    caption += "\n" + attribution

                    links = []

                    for label, key in [
                        ("来源", "source_url"),
                        ("许可", "license_url"),
                    ]:
                        url = metadata.get(key, "")

                        if (
                            isinstance(url, str)
                            and url.startswith("https://")
                        ):
                            links.append(
                                f'<a href="{html.escape(url, quote=True)}">'
                                f'{label}</a>'
                            )

                    credits.append(
                        f"<small>{html.escape(poi.name)} · "
                        f"{html.escape(attribution)} "
                        f"{' · '.join(links)}</small>"
                    )

                gallery.append((picture, caption))

            except Exception:
                notices.append(
                    f"{html.escape(poi.name)}：图片暂不可用；"
                    "文字行程不受影响。"
                )

    return gallery, "\n\n".join(notices + credits)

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


def image_data(poi):
    """Load a matched local POI image and return an embedded data URL."""
    try:
        image_id = find_poi_image(poi)
        relative = POI_IMAGE_PATHS.get(image_id) if image_id else None
        if not relative:
            return ""

        relative_path = Path(relative)
        if relative_path.is_absolute():
            return ""

        local_path = (PROJECT_ROOT / relative_path).resolve()
        if not local_path.is_relative_to(PROJECT_ROOT):
            return ""

        with Image.open(local_path) as source:
            picture = source.convert("RGB")
            picture.thumbnail((1200, 800))
            buffer = io.BytesIO()
            picture.save(buffer, format="JPEG", quality=84, optimize=True)

        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        # A missing or unreadable image must not break the itinerary.
        return ""


def render_itinerary_html(itinerary):
    """Render itinerary and map without changing the API's four outputs."""
    body = render_itinerary_cards(itinerary)
    provider = service.map if os.getenv("TRIPMIND_MAP_DIRECTIONS", "0") == "1" else None
    try:
        return wrap_itinerary(body, itinerary, route_provider=provider)
    except Exception:
        # Map data/rendering must never prevent the actual travel plan from displaying.
        return body + '<p class="tm-helper-text">地图暂不可用，文字行程不受影响。</p>'


def render_itinerary_cards(itinerary):
    if itinerary.planning_scope == "joint":
        from tripmind.trip_report import joint_html
        return joint_html(itinerary, image_for_poi=image_data)
    """Render a personalized itinerary as image-rich HTML cards."""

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

def history_items(v):return [x.strip() for x in re.split(r"[\n,;，；]+",v or "") if x.strip()]
def generate(country,city,start_date,days,budget,currency,age_group,travel_group,interests,pace,transport,travel_history,notes,origin_city="",party_size=1,rooms=1,intercity_mode="auto",return_trip=True,include_essentials=True,exclude_poi_ids=None):
    try:
        p=UserProfile(country=(country or "China").strip(),city=city.strip() or "杭州",start_date=start_date.strip() or None,days=int(days),budget=float(budget),currency=currency,age_group=age_group,travel_group=travel_group,interests=interests or ["culture"],pace=pace,transport_preference=transport,travel_history=history_items(travel_history),special_preferences=[x.strip() for x in notes.split(",") if x.strip()],origin_city=origin_city.strip(),party_size=int(party_size),rooms=int(rooms),intercity_mode=intercity_mode,return_trip=return_trip,include_essentials=include_essentials)
        excluded = set(exclude_poi_ids or ())
        result = service.plan(p, exclude_poi_ids=excluded)
        candidates = city_pois(service.pois, result.profile.city, result.profile.country)
        selection = gr.CheckboxGroup(
            choices=[(poi.name, poi.poi_id) for poi in candidates],
            value=[poi.poi_id for poi in candidates if poi.poi_id in excluded],
        )
        gallery, image_details = itinerary_images(result)
        if not any(day.items for day in result.days):
            return (
    '<div class="tm-empty-state">'
    '<h3>暂时无法生成可行行程</h3>'
    '<p>当前景点可能无法满足开放时间、游玩时长或预算要求。'
    '请调整预算或减少排除的景点后重新尝试。</p>'
    '</div>',
    selection,
    gallery,
    image_details,
)
        text = render_itinerary_html(result)
        if any(not day.items for day in result.days):
            text = "部分日期无法安排可行 POI，请减少排除项或调整预算、天数。\n\n" + text
        return text, selection, gallery, image_details
    except ValueError as exc:
        selection = gr.skip() if exclude_poi_ids is not None else gr.CheckboxGroup(choices=[], value=[])
        return (
            '<div class="tm-friendly-notice">'
            '<strong>无法规划行程</strong><br>'
            + html.escape(str(exc))
            + '</div>',
            selection,
            [],
            "",
        )
    except Exception:
        selection = gr.skip() if exclude_poi_ids is not None else gr.CheckboxGroup(choices=[], value=[])
        return (
            '<div class="tm-friendly-notice">'
            '<strong>暂时无法生成行程</strong><br>'
            '请检查输入信息后重试。如问题持续存在，请查看 CMD 运行日志。'
            '</div>',
            selection,
            [],
            "",
        )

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


def ai_suggest(country, city, start_date, days, budget,
               currency, age_group, travel_group, interests, pace, transport, travel_history, notes, origin_city="", party_size=1, rooms=1, intercity_mode="auto", return_trip=True, include_essentials=True):
    try:
        profile = UserProfile(
            country=(country or "China").strip(), city=city.strip() or "杭州",
            start_date=start_date.strip() or None, days=int(days), budget=float(budget),
            currency=currency, age_group=age_group, travel_group=travel_group,
            interests=interests or ["culture"], pace=pace, transport_preference=transport,
            travel_history=history_items(travel_history),
            origin_city=origin_city.strip(), party_size=int(party_size), rooms=int(rooms),
            intercity_mode=intercity_mode, return_trip=return_trip, include_essentials=include_essentials,
            special_preferences=[value.strip() for value in notes.split(",") if value.strip()],
        )
        itinerary = service.plan(profile)
        return f"排序器：{itinerary.personalization_status}", summarize_ai_itinerary(itinerary)
    except Exception as exc:
        return f"暂时无法生成行程摘要（{type(exc).__name__}）。请检查表单后重试。", ""


# Keep all existing endpoint inputs/outputs; only the presentation changes.
UI_CSS = (PROJECT_ROOT / "styles" / "tripmind.css").read_text(encoding="utf-8")
UI_JS = (PROJECT_ROOT / "styles" / "tripmind_map.js").read_text(encoding="utf-8")
UI_HEAD = """
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
 integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="anonymous">
<script defer src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
 integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin="anonymous"></script>
"""
# Gradio 6 accepts styling on launch; older supported installations accept it
# on Blocks. Both the actual app and the HTTP smoke test use launch_demo().
_style_options = {"theme": gr.themes.Base(), "css": UI_CSS, "head": UI_HEAD, "js": UI_JS}
_launch_params = inspect.signature(gr.Blocks.launch).parameters
_launch_styles = {key: value for key, value in _style_options.items() if key in _launch_params}
_block_styles = {key: value for key, value in _style_options.items() if key not in _launch_styles}


def launch_demo(**kwargs):
    return demo.launch(**{**_launch_styles, **kwargs})


with gr.Blocks(title="TripMind | AI Travel Planner", analytics_enabled=False, fill_width=True,
               elem_id="tripmind-app", **_block_styles) as demo:
    with gr.Column(elem_id="tripmind-workspace", elem_classes=["tm-shell"]):
        gr.HTML(
            '<header class="tm-nav"><div class="tm-wordmark"><span class="tm-logo">✦</span>'
            '<div>TripMind <small>AI TRAVEL STUDIO</small></div></div>'
            '<div class="tm-nav-links"><span class="tm-nav-active">行程工作台</span>'
            '<span>个性化旅行推荐</span></div>'
            '<span class="tm-nav-caption">TRIPMIND / WORKSPACE 2.0</span></header>'
        )
        with gr.Row(elem_classes=["tm-main-layout"]):
            with gr.Column(scale=1, min_width=280, elem_classes=["tm-panel", "tm-form-panel"]):
                gr.Markdown("### 旅行设置\n目的地、预算和个人偏好", elem_classes=["tm-panel-heading"])
                gr.Markdown("01　目的地与日期", elem_classes=["tm-section-title"])
                country = gr.Textbox(value="China", label="国家 / 地区", elem_classes=["tm-field"])
                city = gr.Textbox(value="杭州", label="目的地城市", elem_classes=["tm-field"])
                start_date = gr.Textbox(value=date.today().isoformat(), label="出发日期（YYYY-MM-DD）", elem_classes=["tm-field"])
                days = gr.Slider(1, 5, value=2, step=1, label="旅行天数", elem_classes=["tm-field"])
                gr.Markdown("02　预算与同行人", elem_classes=["tm-section-title"])
                with gr.Row():
                    budget = gr.Slider(300, 8000, value=1500, step=100, label="总预算", elem_classes=["tm-field"], scale=3, min_width=125)
                    currency = gr.Dropdown(["CNY", "JPY", "USD", "EUR", "GBP"], value="CNY", label="币种", elem_classes=["tm-field"], scale=1, min_width=75)
                with gr.Row():
                    age_group = gr.Dropdown(["<18", "18-25", "26-40", "41-60", "60+"], value="18-25", label="年龄段", elem_classes=["tm-field"], min_width=100)
                    travel_group = gr.Dropdown([("独自", "solo"), ("情侣", "couple"), ("朋友", "friends"), ("家庭", "family"), ("父母", "parents")], value="couple", label="同行人群", elem_classes=["tm-field"], min_width=100)
                gr.Markdown("03　旅行偏好", elem_classes=["tm-section-title"])
                interests = gr.CheckboxGroup(
                    [(label, value) for label, value in zip(["摄影", "美食", "文化", "历史", "自然", "博物馆", "建筑", "夜景", "购物"], INTERESTS)],
                    value=["photography", "food", "culture"], label="感兴趣的体验", elem_classes=["tm-field"])
                pace = gr.Radio([("轻松", "relaxed"), ("适中", "normal"), ("紧凑", "intensive")], value="relaxed", label="出游节奏", elem_classes=["tm-field"])
                transport = gr.Radio([("步行", "walking"), ("驾车", "driving"), ("骑行", "cycling"), ("公共交通", "transit")], value="walking", label="市内交通", elem_classes=["tm-field"])
                with gr.Accordion("食宿与跨城交通", open=False, elem_classes=["tm-accordion"]):
                    include_essentials = gr.Checkbox(value=True, label="纳入餐饮、住宿和交通总预算")
                    origin_city = gr.Textbox(value="上海", label="出发城市（留空表示已在目的地）")
                    with gr.Row():
                        party_size = gr.Number(value=2, precision=0, minimum=1, maximum=20, label="出行人数", min_width=100)
                        rooms = gr.Number(value=1, precision=0, minimum=1, maximum=20, label="每晚房间数", min_width=100)
                    intercity_mode = gr.Dropdown([("自动", "auto"), ("火车", "train"), ("飞机", "flight")], value="train", label="跨城方式")
                    return_trip = gr.Checkbox(value=True, label="安排返回出发城市的班次")
                    gr.Markdown("预算为全部人数合计；食宿与班次为静态快照，市内交通费为估算，不执行预订。请自行确认入住人数限制。", elem_classes=["tm-helper-text"])
                with gr.Accordion("更多个性化偏好", open=False, elem_classes=["tm-accordion"]):
                    travel_history = gr.Textbox(value="", lines=3, label="曾经访问 / 喜欢的地点", placeholder="例如：故宫, 苏州博物馆, 西安城墙", elem_classes=["tm-field"])
                    notes = gr.Textbox(value="avoid_crowds,prefer_night_view", lines=2, label="特殊偏好（逗号分隔）", elem_classes=["tm-field"])
                submit = gr.Button("生成我的行程", variant="primary", elem_classes=["tm-primary-btn"])

            with gr.Column(scale=2, min_width=390, elem_classes=["tm-results-panel"]):
                with gr.Row(elem_classes=["tm-results-heading"]):
                    gr.Markdown("### 我的旅行计划\n行程 · 路线 · 费用", elem_classes=["tm-panel-heading"])
                    gr.Markdown("推荐结果与地图联动", elem_classes=["tm-status-label"])
                with gr.Tabs():
                    with gr.Tab("行程总览"):
                        output = gr.HTML(value=(
                            '<div class="tm-plan-workspace"><div class="tm-welcome"><div class="tm-welcome-symbol">✦</div>'
                            '<h2>准备好探索了吗？</h2><p>填写左侧旅行信息，点击生成行程。</p>'
                            '<div class="tm-welcome-grid"><div><strong>为你推荐</strong><span>兴趣、同行人群与历史偏好</span></div>'
                            '<div><strong>合理安排</strong><span>时间、路程与预算约束</span></div>'
                            '<div><strong>灵活调整</strong><span>排除景点并重新规划</span></div></div></div>'
                            '<aside class="tm-map-panel tm-map-placeholder"><span class="tm-kicker">EXPLORE YOUR ROUTE</span>'
                            '<h3>旅行地图</h3><div class="tm-map-placeholder-art"><span>⌖</span></div>'
                            '<p>生成行程后，在地图中查看每日景点与路线。</p></aside></div>'
                        ), elem_classes=["tm-itinerary-output"])
                    with gr.Tab("调整景点"):
                        gr.Markdown("勾选不想去的候选景点，然后重新规划。")
                        excluded_pois = gr.CheckboxGroup(choices=[], value=[], label="排除景点", elem_classes=["tm-field"])
                        replan = gr.Button("更新行程", variant="secondary", elem_classes=["tm-secondary-btn"])
                        gr.Markdown("更新后返回「行程总览」查看新结果。", elem_classes=["tm-helper-text"])
                    with gr.Tab("景点图片与来源"):
                        gallery = gr.Gallery(label="行程中的景点", columns=3, object_fit="cover", interactive=False, format="jpeg", elem_classes=["tm-gallery"])
                        image_details = gr.Markdown(value=IMAGE_MAP_WARNING, elem_classes=["tm-image-details"])
                    with gr.Tab("文字行程"):
                        gr.Markdown("使用当前表单生成便于阅读的文字摘要。")
                        ai_button = gr.Button("生成行程摘要", elem_classes=["tm-secondary-btn"])
                        ai_status = gr.Markdown(f"排序器：{service.personalization_status}", elem_classes=["tm-helper-text"])
                        ai_summary = gr.Markdown()
                gr.Markdown("可用目的地：" + ", ".join(service.available_cities), elem_classes=["tm-helper-text"])
    profile_inputs = [
        country,
        city,
        start_date,
        days,
        budget,
        currency,
        age_group,
        travel_group,
        interests,
        pace,
        transport,
        travel_history,
        notes,
        origin_city,
        party_size,
        rooms,
        intercity_mode,
        return_trip,
        include_essentials,
    ]

    ai_button.click(
        ai_suggest,
        inputs=profile_inputs,
        outputs=[ai_status, ai_summary],
        api_name="ai_suggest",
    )

    submit.click(
        generate,
        inputs=profile_inputs,
        outputs=[
            output,
            excluded_pois,
            gallery,
            image_details,
        ],
        api_name="plan",
    )

    replan.click(
        generate,
        inputs=[*profile_inputs, excluded_pois],
        outputs=[
            output,
            excluded_pois,
            gallery,
            image_details,
        ],
        api_name="replan",
    )



if __name__ == "__main__":
    launch_demo()
