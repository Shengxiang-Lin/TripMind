"""Small tests for bounded option selection without network or model weights."""
import unittest
from types import SimpleNamespace

from tripmind.joint_planner import UnifiedTripPlanner
from tripmind.models import UserProfile


class JointOptionsTests(unittest.TestCase):
    def test_rank_combinations_preserves_budget_time_priority(self):
        p = UserProfile(city="杭州", budget=300, days=2, party_size=2, rooms=1)
        hotel = SimpleNamespace(ticket_price=100)
        early = {"cost_per_person": 50, "arrival_min": 600}
        late = {"cost_per_person": 50, "arrival_min": 700}
        over_budget = {"cost_per_person": 100, "arrival_min": 600}
        options = UnifiedTripPlanner._rank_combinations(
            p, [hotel], [late, over_budget, early], [None]
        )
        self.assertEqual([o[0] for o in options], [200, 270])
        self.assertEqual([o[2] for o in options], [early, late])

    def test_combinations_have_fixed_search_limit(self):
        p = UserProfile(city="杭州", budget=1000, days=1)
        incoming = [{"cost_per_person": 10, "arrival_min": 600 + i} for i in range(25)]
        options = UnifiedTripPlanner._rank_combinations(p, [None], incoming, [None])
        self.assertEqual(len(options), 18)
        self.assertEqual([o[2] for o in options], incoming[:18])
