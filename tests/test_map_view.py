"""Map payload regressions; no API credentials or browser required."""
import html
import json
import re
import unittest
from tripmind.map_view import build_map_payload, venue_location, wrap_itinerary
from tripmind.models import UserProfile, Itinerary, DayPlan, ScheduleItem, POI, RouteLeg


def place(key, lon):
    return POI(key, "杭州", key, "museum", lon, 30.2, 10, 60, "09:00", "17:00", .5, [], [])


class MapViewTests(unittest.TestCase):
    def setUp(self):
        a, b = place("<a>", 120.1), place("B", 120.2)
        self.a, self.b = a, b
        self.profile = UserProfile("杭州", days=1)
        self.leg = RouteLeg(a.name, b.name, 3, 40, "walking", "openrouteservice", True)
        self.day = DayPlan(1, [ScheduleItem(a, 540, 600, .8),
                               ScheduleItem(b, 640, 700, .7, self.leg)], 20, 3, 40)
        self.it = Itinerary(self.profile, [self.day], 20, [])

    def test_matrix_schematic_and_html_escape(self):
        payload = build_map_payload(self.it)
        day = payload["days"][0]
        self.assertEqual(day["markers"][0]["coords"], [30.2, 120.1])
        self.assertEqual([m["symbol"] for m in day["markers"]], ["1", "2"])
        self.assertEqual(day["segments"][0]["points"], [[30.2, 120.1], [30.2, 120.2]])
        self.assertFalse(day["segments"][0]["road_geometry"])
        self.assertTrue(day["segments"][0]["matrix_grounded"])
        output = wrap_itinerary("<p>body</p>", self.it)
        self.assertNotIn("<a>", output)
        raw = re.search(r'data-tm-map="([^"]+)"', output).group(1)
        self.assertEqual(json.loads(html.unescape(raw)), payload)

    def test_optional_directions_and_coordinates(self):
        class Provider:
            def __init__(self): self.calls = 0
            def route(self, a, b, mode):
                self.calls += 1
                return RouteLeg(a.name, b.name, 3, 40, mode, "ors", True,
                                [[120.1, 30.2], [120.15, 30.21], [120.2, 30.2]])
        provider = Provider()
        line = build_map_payload(self.it, provider)["days"][0]["segments"][0]
        self.assertTrue(line["road_geometry"])
        self.assertEqual(line["points"][1], [30.21, 120.15])
        self.assertEqual(provider.calls, 1)
        self.assertFalse(build_map_payload(self.it, provider, 0)["has_road_geometry"])
        self.assertEqual(provider.calls, 1)

    def test_joint_uses_only_explicit_route_endpoints(self):
        meal = place("餐厅", 120.15)
        self.it.planning_scope = "joint"
        self.day.activities = [
            dict(kind="attraction", name=self.a.name, poi_id=self.a.poi_id,
                 start_min=540,end_min=600,cost=10,location=venue_location(self.a)),
            dict(kind="meal",name=meal.name,start_min=620,end_min=650,cost=20,
                 location=venue_location(meal), route_origin=venue_location(self.a),
                 travel_from_previous=vars(self.leg)),
            dict(kind="attraction",name=self.b.name,poi_id=self.b.poi_id,
                 start_min=670,end_min=700,cost=10,location=venue_location(self.b))
        ]
        day = build_map_payload(self.it)["days"][0]
        self.assertEqual([m["symbol"] for m in day["markers"]], ["1", "餐", "2"])
        self.assertEqual(len(day["segments"]), 1)
        self.assertEqual(day["segments"][0]["points"][-1], [30.2, 120.15])
        self.a.source_metadata["approximate_terminal"] = True
        self.assertIsNone(venue_location(self.a))


if __name__ == "__main__":
    unittest.main()
