"""Gradio layout and endpoint wiring for the travel workspace."""
from __future__ import annotations

from datetime import date
import inspect

import gradio as gr

from tripmind.config import PROJECT_ROOT
from tripmind.ui.images import IMAGE_MAP_WARNING

INTERESTS = ["photography", "food", "culture", "history", "nature", "museum",
             "architecture", "night_view", "shopping"]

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


def launch(demo, **kwargs):
    """Use one style configuration for all application entrypoints."""
    return demo.launch(**{**_launch_styles, **kwargs})


def build_demo(service, generate, ai_suggest):
    """Construct the UI while preserving public API input/output ordering."""
    cities = service.available_cities
    if not cities:
        raise ValueError("No destinations available in the configured POI catalog")
    full_planning = service.joint_planner is not None
    default_city = "杭州" if "杭州" in cities else cities[0]
    with gr.Blocks(title="TripMind | AI Travel Planner", analytics_enabled=False, fill_width=True,
                   elem_id="tripmind-app", **_block_styles) as demo:
        with gr.Column(elem_id="tripmind-workspace", elem_classes=["tm-shell"]):
            gr.HTML(
                '<header class="tm-nav"><div class="tm-wordmark"><span class="tm-logo">✦</span>'
                '<div>TripMind <small>AI TRAVEL STUDIO</small></div></div>'
                '<div class="tm-nav-links"><span class="tm-nav-active">行程工作台</span>'
                '<span>个性化旅行推荐</span></div>'
                '<span class="tm-nav-caption">TRIPMIND / TRAVEL WORKSPACE</span></header>'
            )
            with gr.Row(elem_classes=["tm-main-layout"]):
                with gr.Column(scale=1, min_width=280, elem_classes=["tm-panel", "tm-form-panel"]):
                    gr.Markdown("### 旅行设置\n目的地、预算和个人偏好", elem_classes=["tm-panel-heading"])
                    gr.Markdown("完整规划模式" if full_planning else "演示模式 · 仅景点规划，完整食宿交通需构建生产数据包。", elem_classes=["tm-helper-text"])
                    gr.Markdown("01　目的地与日期", elem_classes=["tm-section-title"])
                    country = gr.Dropdown(["China"], value="China", label="国家 / 地区", interactive=False, elem_classes=["tm-field"])
                    city = gr.Dropdown(cities, value=default_city, label="目的地城市", elem_classes=["tm-field"])
                    start_date = gr.Textbox(value=date.today().isoformat(), label="出发日期（YYYY-MM-DD）", elem_classes=["tm-field"])
                    days = gr.Slider(1, 5, value=2, step=1, label="旅行天数", elem_classes=["tm-field"])
                    gr.Markdown("02　预算与同行人", elem_classes=["tm-section-title"])
                    with gr.Row():
                        budget = gr.Slider(300, 8000, value=1500, step=100, label="总预算", elem_classes=["tm-field"], scale=3, min_width=125)
                        currency = gr.Dropdown(["CNY"], value="CNY", label="币种", interactive=False, elem_classes=["tm-field"], scale=1, min_width=75)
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
                        include_essentials = gr.Checkbox(value=full_planning, interactive=full_planning, label="纳入餐饮、住宿和交通总预算")
                        origin_city = gr.Textbox(value="上海" if full_planning else "", label="出发城市（留空表示已在目的地）", interactive=full_planning)
                        with gr.Row():
                            party_size = gr.Number(value=2, precision=0, minimum=1, maximum=20, label="出行人数", min_width=100)
                            rooms = gr.Number(value=1, precision=0, minimum=1, maximum=20, label="每晚房间数", min_width=100)
                        intercity_mode = gr.Dropdown([("自动", "auto"), ("火车", "train"), ("飞机", "flight")], value="train", label="跨城方式")
                        return_trip = gr.Checkbox(value=True, label="安排返回出发城市的班次")
                        gr.Markdown("完整规划的预算为全部人数合计；仅景点模式按单人门票预算计算。食宿与班次为静态快照，市内交通费为估算，不执行预订。", elem_classes=["tm-helper-text"])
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
                    gr.Markdown("可用目的地：" + ", ".join(cities), elem_classes=["tm-helper-text"])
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
    return demo
