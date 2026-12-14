from __future__ import annotations
from pathlib import Path
import html
import os,re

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

from tripmind.data import city_pois
from tripmind.models import UserProfile
from tripmind.service import TripMindService
from tripmind.ui.images import itinerary_images
from tripmind.ui.layout import build_demo, launch
from tripmind.ui.render import render_itinerary_html as render_result, summarize_ai_itinerary

service = TripMindService()


def render_itinerary_html(itinerary):
    provider = service.map if os.getenv("TRIPMIND_MAP_DIRECTIONS", "0") == "1" else None
    return render_result(itinerary, route_provider=provider)


def history_items(v):return [x.strip() for x in re.split(r"[\n,;，；]+",v or "") if x.strip()]
def build_profile(country, city, start_date, days, budget, currency, age_group,
                  travel_group, interests, pace, transport, travel_history, notes,
                  origin_city, party_size, rooms, intercity_mode, return_trip,
                  include_essentials):
    """Normalize the shared form for both planning and text-summary requests."""
    return UserProfile(
        country=(country or "China").strip(), city=city.strip() or "杭州",
        start_date=start_date.strip() or None, days=int(days), budget=float(budget),
        currency=currency, age_group=age_group, travel_group=travel_group,
        interests=interests or ["culture"], pace=pace, transport_preference=transport,
        travel_history=history_items(travel_history),
        special_preferences=[x.strip() for x in notes.split(",") if x.strip()],
        origin_city=origin_city.strip(), party_size=int(party_size), rooms=int(rooms),
        intercity_mode=intercity_mode, return_trip=return_trip,
        include_essentials=include_essentials,
    )


def generate(country,city,start_date,days,budget,currency,age_group,travel_group,interests,pace,transport,travel_history,notes,origin_city="",party_size=1,rooms=1,intercity_mode="auto",return_trip=True,include_essentials=True,exclude_poi_ids=None):
    try:
        p = build_profile(
            country, city, start_date, days, budget, currency, age_group, travel_group,
            interests, pace, transport, travel_history, notes, origin_city, party_size,
            rooms, intercity_mode, return_trip, include_essentials
        )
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


def ai_suggest(country, city, start_date, days, budget,
               currency, age_group, travel_group, interests, pace, transport, travel_history, notes, origin_city="", party_size=1, rooms=1, intercity_mode="auto", return_trip=True, include_essentials=True):
    try:
        profile = build_profile(
            country, city, start_date, days, budget, currency, age_group, travel_group,
            interests, pace, transport, travel_history, notes, origin_city, party_size,
            rooms, intercity_mode, return_trip, include_essentials
        )
        itinerary = service.plan(profile)
        return f"排序器：{itinerary.personalization_status}", summarize_ai_itinerary(itinerary)
    except Exception as exc:
        return f"暂时无法生成行程摘要（{type(exc).__name__}）。请检查表单后重试。", ""


demo = build_demo(service, generate, ai_suggest)


def launch_demo(**kwargs):
    return launch(demo, **kwargs)


if __name__ == "__main__":
    launch_demo()
