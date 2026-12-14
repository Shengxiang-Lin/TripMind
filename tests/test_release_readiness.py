"""Regression tests for clean installs, UI defaults and static resources."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tripmind.bundle import resolve_runtime_data
from tripmind.config import _set_path
from tripmind.processing.common import sha256, write_json
from tripmind.ui import images


class DataModeTests(unittest.TestCase):
    def test_auto_fallback_only_for_default_bundle(self):
        with TemporaryDirectory() as temp:
            default = Path(temp) / "production"
            custom = Path(temp) / "custom"
            def resolve(value):
                return default if str(value) == "data/processed/production" else Path(value)
            with patch("tripmind.bundle.resolve_project_path", side_effect=resolve):
                self.assertIs(resolve_runtime_data({"use_processed": "auto"})["use_processed"], False)
                self.assertIs(resolve_runtime_data({"use_processed": False, "bundle_root": str(custom)})["use_processed"], False)
                with self.assertRaises(FileNotFoundError):
                    resolve_runtime_data({"use_processed": True})
                with self.assertRaises(FileNotFoundError):
                    resolve_runtime_data({"use_processed": "auto", "bundle_root": str(custom)})
                run = custom / "runs" / "verified"
                run.mkdir(parents=True)
                (run / "fixture").write_text("verified")
                manifest = {"schema_version": 1, "build_id": "verified", "validation_passed": True,
                            "artifacts": {"fixture": sha256(run / "fixture")}}
                write_json(run / "manifest.json", manifest)
                write_json(custom / "current.json", {"path": "runs/verified", "build_id": "verified",
                           "manifest_sha256": sha256(run / "manifest.json")})
                data = resolve_runtime_data({"use_processed": "auto", "bundle_root": str(custom)})
                self.assertEqual(data["bundle_id"], "verified")
                self.assertIs(data["use_processed"], True)
                (run / "fixture").write_text("damaged")
                with self.assertRaises(ValueError):
                    resolve_runtime_data({"use_processed": "auto", "bundle_root": str(custom)})
                default.mkdir()
                (default / "current.json").write_text("invalid")
                with self.assertRaises(json.JSONDecodeError):
                    resolve_runtime_data({"use_processed": "auto"})

    def test_environment_mode_coercion(self):
        for initial in ("auto", True, False):
            config = {"data": {"use_processed": initial}}
            for value, expected in (("false", False), ("true", True), ("auto", "auto")):
                _set_path(config, "data.use_processed", value)
                self.assertEqual(config["data"]["use_processed"], expected)
            with self.assertRaises(ValueError):
                _set_path(config, "data.use_processed", "typo")


class StaticImageTests(unittest.TestCase):
    def test_images_are_complete_and_attributed(self):
        self.assertFalse(images.IMAGE_MAP_WARNING)
        self.assertTrue(images.POI_IMAGE_METADATA)
        for image_id, metadata in images.POI_IMAGE_METADATA.items():
            with self.subTest(image=image_id):
                path = images.resolve_image_path(image_id)
                self.assertTrue(path.is_file())
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), metadata["sha256"])
                self.assertTrue(metadata["license"] and metadata["author"])
        with patch.dict(images.POI_IMAGE_PATHS, {"invalid": "README.md"}):
            with self.assertRaises(ValueError):
                images.resolve_image_path("invalid")

    def test_alias_does_not_match_another_city(self):
        self.assertIsNone(images.find_poi_image(SimpleNamespace(poi_id="unknown", name="西湖", city="苏州")))


class UIDefaultTests(unittest.TestCase):
    def test_defaults_follow_catalog_capability(self):
        from tripmind.ui.layout import build_demo
        for full in (False, True):
            service = SimpleNamespace(
                available_cities=["苏州", "杭州"] if full else ["杭州"],
                joint_planner=object() if full else None,
                personalization_status="heuristic",
            )
            # Gradio checks the number of positional parameters during construction.
            def callback(*args):
                return None
            demo = build_demo(service, callback, callback)
            try:
                fields = {c["props"].get("label"): c["props"] for c in demo.config["components"]}
                self.assertEqual(fields["目的地城市"]["value"], "杭州")
                self.assertEqual(fields["币种"]["value"], "CNY")
                self.assertEqual(fields["纳入餐饮、住宿和交通总预算"]["value"], full)
                self.assertEqual(fields["纳入餐饮、住宿和交通总预算"]["interactive"], full)
                self.assertEqual(fields["出发城市（留空表示已在目的地）"]["value"], "上海" if full else "")
            finally:
                demo.close()
