"""Geometry, leakage and split tests. Run: python -m pytest tests/ -q
(or: python -m unittest discover tests)"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features import (FEATURES, FORBIDDEN_FEATURES, build_X,
                          distance_to_goal, freeze_frame_features,
                          is_cutback, shot_angle_deg)
from src.train import chronological_match_split


class TestGeometry(unittest.TestCase):
    def test_penalty_spot_distance(self):
        # Penalty spot is 12 yards/units from goal centre in StatsBomb coords.
        self.assertAlmostEqual(distance_to_goal(108, 40), 12.0, places=6)

    def test_distance_on_goal_line_centre_is_zero(self):
        self.assertAlmostEqual(distance_to_goal(120, 40), 0.0, places=6)

    def test_penalty_spot_angle(self):
        # atan geometry: 2*atan(4/12) = 36.87 degrees.
        self.assertAlmostEqual(shot_angle_deg(108, 40),
                               2 * math.degrees(math.atan(4 / 12)), places=4)

    def test_angle_symmetric_about_centre(self):
        self.assertAlmostEqual(shot_angle_deg(105, 30),
                               shot_angle_deg(105, 50), places=9)

    def test_central_shot_sees_more_goal_than_wide_shot(self):
        # Same x, central vs wide: central angle must be larger.
        self.assertGreater(shot_angle_deg(110, 40), shot_angle_deg(110, 20))

    def test_closer_shot_sees_more_goal(self):
        self.assertGreater(shot_angle_deg(114, 40), shot_angle_deg(96, 40))

    def test_angle_shrinks_with_distance(self):
        angles = [shot_angle_deg(x, 40) for x in (118, 110, 100, 80, 60)]
        self.assertEqual(angles, sorted(angles, reverse=True))

    def test_distance_pythagoras(self):
        self.assertAlmostEqual(distance_to_goal(117, 44), 5.0, places=6)  # 3-4-5


class TestFreezeFrame(unittest.TestCase):
    def _frame(self):
        return [
            # Opponent defender directly between shooter (108,40) and goal
            {"location": [114.0, 40.0], "teammate": False,
             "position": {"name": "Right Center Back"}},
            # Opponent far away, outside the shooter-goal triangle
            {"location": [90.0, 10.0], "teammate": False,
             "position": {"name": "Left Back"}},
            # Goalkeeper on his line
            {"location": [119.0, 40.0], "teammate": False,
             "position": {"name": "Goalkeeper"}},
            # Teammate in the triangle -- must not count as a defender
            {"location": [112.0, 40.0], "teammate": True,
             "position": {"name": "Center Forward"}},
        ]

    def test_defenders_in_triangle_excludes_gk_and_teammates(self):
        f = freeze_frame_features(108, 40, self._frame())
        self.assertEqual(f["defenders_in_triangle"], 1)

    def test_nearest_opponent_and_gk_distances(self):
        f = freeze_frame_features(108, 40, self._frame())
        self.assertAlmostEqual(f["nearest_opponent_dist"], 6.0, places=6)
        self.assertAlmostEqual(f["gk_dist_to_shooter"], 11.0, places=6)
        self.assertAlmostEqual(f["gk_dist_to_goal"], 1.0, places=6)

    def test_missing_frame_gives_nan(self):
        f = freeze_frame_features(108, 40, None)
        self.assertTrue(math.isnan(f["defenders_in_triangle"]))

    def test_cutback_proxy(self):
        self.assertEqual(is_cutback(110, 116), 1)   # assist deeper, in box
        self.assertEqual(is_cutback(110, 105), 0)   # assist behind shot
        self.assertEqual(is_cutback(95, 100), 0)    # assist outside box
        self.assertEqual(is_cutback(110, None), 0)  # no assist


class TestLeakageAndSplit(unittest.TestCase):
    def test_no_forbidden_features(self):
        self.assertFalse(FORBIDDEN_FEATURES.intersection(FEATURES))

    def test_build_X_excludes_outcome_and_statsbomb_xg(self):
        row = {c: 0 for c in FEATURES}
        row.update({c: "Open Play" for c in
                    ["body_part", "technique", "shot_type", "play_pattern",
                     "assist_type", "pass_height"]})
        row.update({"is_goal": 1, "outcome": "Goal", "statsbomb_xg": 0.9})
        X = build_X(pd.DataFrame([row]))
        self.assertNotIn("is_goal", X.columns)
        self.assertNotIn("statsbomb_xg", X.columns)
        self.assertEqual(list(X.columns), FEATURES)

    def test_chronological_split_no_match_overlap(self):
        rows = []
        for m in range(10):
            for _ in range(3):
                rows.append({"match_id": m,
                             "match_date": f"2015-08-{m + 1:02d}"})
        train, test, info = chronological_match_split(pd.DataFrame(rows))
        self.assertFalse(set(train["match_id"]) & set(test["match_id"]))
        self.assertLess(train["match_date"].max(), test["match_date"].min())
        self.assertEqual(info["test_matches"], 2)  # last 20% of 10 matches


if __name__ == "__main__":
    unittest.main()


class TestEdgeCases(unittest.TestCase):
    """Regression tests for bugs found in the 2026-12-27 test pass."""

    def test_split_two_matches_still_splits(self):
        # round(2 * 0.2) == 0 used to make iloc[-0] select every match as
        # test, leaving an empty train set and a cryptic TypeError.
        rows = [{"match_id": m, "match_date": f"2015-08-{m + 1:02d}"}
                for m in range(2) for _ in range(3)]
        train, test, info = chronological_match_split(pd.DataFrame(rows))
        self.assertEqual((info["train_matches"], info["test_matches"]), (1, 1))
        self.assertFalse(train.empty or test.empty)

    def test_split_rejects_bad_fraction_and_single_date(self):
        rows = [{"match_id": m, "match_date": f"2015-08-{m + 1:02d}"}
                for m in range(10)]
        with self.assertRaises(ValueError):
            chronological_match_split(pd.DataFrame(rows), 0.0)
        same_day = [{"match_id": m, "match_date": "2015-08-01"}
                    for m in range(10)]
        with self.assertRaises(ValueError):
            chronological_match_split(pd.DataFrame(same_day))

    def test_freeze_frame_tolerates_missing_position_and_location(self):
        frame = [
            {"location": [114.0, 40.0], "teammate": False, "position": None},
            {"teammate": False, "position": {"name": "Goalkeeper"}},
        ]
        f = freeze_frame_features(108, 40, frame)
        self.assertEqual(f["defenders_in_triangle"], 1)
        self.assertTrue(math.isnan(f["gk_dist_to_shooter"]))

    def test_cutback_missing_assist_variants(self):
        self.assertEqual(is_cutback(110, float("nan")), 0)
        self.assertEqual(is_cutback(110, pd.NA), 0)

    def test_every_forbidden_column_is_excluded(self):
        row = {c: 0 for c in FEATURES}
        row.update({c: "Open Play" for c in
                    ["body_part", "technique", "shot_type", "play_pattern",
                     "assist_type", "pass_height"]})
        row.update({c: 1 for c in FORBIDDEN_FEATURES})
        X = build_X(pd.DataFrame([row]))
        self.assertTrue(FORBIDDEN_FEATURES.isdisjoint(X.columns))
