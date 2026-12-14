"""Regression tests for shared scoring and the managed UI entrypoint."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.run import launch_app
from tripmind.scoring import normalize_candidate_scores


class ProjectEntrypointTests(unittest.TestCase):
    def test_managed_launch_uses_shared_ui_configuration(self):
        fake_app = SimpleNamespace(
            service=SimpleNamespace(personalization_status="heuristic"),
            launch_demo=Mock(),
        )
        with patch.dict(sys.modules, {"app": fake_app}):
            launch_app(17861)
        fake_app.launch_demo.assert_called_once_with(
            server_name="127.0.0.1", server_port=17861, share=False
        )

    def test_shared_normalization(self):
        self.assertEqual(normalize_candidate_scores([]), [])
        self.assertEqual(normalize_candidate_scores([3]), [0.5])
        self.assertEqual(normalize_candidate_scores([7, 7]), [0.5, 0.5])
        scores = normalize_candidate_scores([-2, 0, 2, 2])
        self.assertLess(scores[0], scores[1])
        self.assertLess(scores[1], scores[2])
        self.assertEqual(scores[2], scores[3])
        self.assertTrue(all(0 < s < 1 for s in scores))
