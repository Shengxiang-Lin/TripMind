"""UI profile construction is independent of Gradio and model initialization."""
import unittest

from tripmind.ui.forms import build_profile, history_items


class UIFormsTests(unittest.TestCase):
    def test_history_delimiters(self):
        self.assertEqual(history_items(" 故宫， 西湖;博物馆\n 公园 "), ["故宫", "西湖", "博物馆", "公园"])
        self.assertEqual(history_items(None), [])

    def test_profile_normalization(self):
        p = build_profile(
            "", " 杭州 ", " ", 2, 1500, "CNY", "18-25", "couple",
            [], "relaxed", "walking", "西湖，故宫", " avoid_crowds, ,",
            " 上海 ", 2, 1, "train", True, True,
        )
        self.assertEqual((p.country, p.city, p.start_date, p.days, p.budget),
                         ("China", "杭州", None, 2, 1500.0))
        self.assertEqual(p.travel_history, ["西湖", "故宫"])
        self.assertEqual(p.special_preferences, ["avoid_crowds"])
        self.assertEqual(p.interests, ["culture"])
        self.assertEqual((p.origin_city, p.party_size, p.rooms), ("上海", 2, 1))
