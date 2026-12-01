"""Pure-Python regression for the joint HTML renderer (no Gradio or network)."""
import unittest
from tripmind.models import UserProfile, Itinerary, DayPlan, ScheduleItem, POI
from tripmind.trip_report import joint_html


class JointHtmlTests(unittest.TestCase):
    def test_budget_provenance_and_attraction_image(self):
        p = UserProfile(city="杭州", origin_city="上海", budget=1000, days=1)
        poi = POI("p1", "杭州", "<景点>", "park", 120, 30, 20, 60,
                  "09:00", "17:00", 0.5, [], [])
        item = ScheduleItem(poi, 600, 660, 0.7)
        day = DayPlan(1, [item], 50, 3.5, 20, activities=[
            {"kind": "attraction", "poi_id": "p1", "name": "<景点>",
             "start_min": 600, "end_min": 660, "cost": 20,
             "travel_from_previous": {"origin": "酒店", "destination": "<景点>",
                                       "duration_min": 20, "distance_km": 3.5, "grounded": False}},
            {"kind": "meal", "meal": "lunch", "name": "餐厅", "start_min": 690,
             "end_min": 720, "cost": 30},
        ])
        it = Itinerary(p, [day], 50, [], cost_breakdown={"tickets": 20, "meals": 30},
                       planning_scope="joint", warnings=["静态快照"])
        result = joint_html(it, image_for_poi=lambda _: "data:image/jpeg;base64,AA==")
        for fragment in ("计划总支出", "剩余预算", "完整行程", "¥50.00", "¥950.00",
                         "<strong>游玩 · &lt;景点&gt;</strong>", "午餐", "估算",
                         "tm-event-image", "静态快照"):
            self.assertIn(fragment, result)
        self.assertNotIn("<景点>", result)
        self.assertNotIn("tm-event-image", joint_html(it))

if __name__ == "__main__":
    unittest.main()
