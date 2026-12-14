"""Local attraction images, safe paths, and source attribution."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

from tripmind.config import PROJECT_ROOT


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
