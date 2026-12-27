"""Percentile + per-90 tests: ranking is within position, 100 = best,
and lower-is-better metrics are inverted."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import add_percentiles, build_player_frame, per90, percentile_rank
import pandas as pd


def make_element(name, element_type, minutes, **stats):
    base = {k: 0 for k in [
        "goals_scored", "assists", "expected_goals", "expected_assists",
        "expected_goal_involvements", "threat", "creativity", "influence",
        "ict_index", "bps", "bonus", "clean_sheets", "goals_conceded",
        "expected_goals_conceded", "saves", "penalties_saved",
        "penalties_missed", "own_goals", "yellow_cards", "red_cards",
        "clearances_blocks_interceptions", "recoveries", "tackles",
        "defensive_contribution", "starts", "total_points", "now_cost"]}
    base.update(stats)
    return {"id": hash(name) % 10000, "web_name": name, "first_name": name,
            "second_name": "Test", "team": 1, "element_type": element_type,
            "minutes": minutes, "selected_by_percent": "1.0", "form": "5.0",
            "status": "a", **base}


def make_frame():
    data = {"teams": [{"id": 1, "short_name": "TST", "name": "Test FC"}],
            "elements": [
                # two forwards: A scores more, concedes less
                make_element("FwdA", 4, 900, goals_scored=10, goals_conceded=5, total_points=80),
                make_element("FwdB", 4, 900, goals_scored=2, goals_conceded=15, total_points=40),
                # a defender outscoring FwdB must not affect FWD percentiles
                make_element("DefA", 2, 900, goals_scored=5, goals_conceded=5, total_points=70),
                # below the minutes threshold -> excluded
                make_element("Cameo", 4, 60, goals_scored=1, total_points=9),
            ]}
    return add_percentiles(build_player_frame(data, min_minutes=450, current_gw=10))


class TestPer90(unittest.TestCase):
    def test_per90(self):
        self.assertAlmostEqual(per90(10, 900), 1.0)
        self.assertAlmostEqual(per90(1, 45), 2.0)

    def test_minutes_threshold_excludes_cameo(self):
        df = make_frame()
        self.assertNotIn("Cameo", set(df["name"]))
        self.assertEqual(len(df), 3)


class TestPercentiles(unittest.TestCase):
    def test_best_in_position_is_100(self):
        df = make_frame().set_index("name")
        self.assertEqual(df.loc["FwdA", "goals_per90_pct"], 100.0)
        self.assertEqual(df.loc["FwdB", "goals_per90_pct"], 50.0)

    def test_percentiles_are_within_position(self):
        # DefA (5 goals) is the only defender: 100th pct among DEFs even
        # though FwdA scored more overall.
        df = make_frame().set_index("name")
        self.assertEqual(df.loc["DefA", "goals_per90_pct"], 100.0)

    def test_lower_is_better_is_inverted(self):
        df = make_frame().set_index("name")
        # FwdA conceded fewer -> higher (better) percentile.
        self.assertGreater(df.loc["FwdA", "goals_conceded_per90_pct"],
                           df.loc["FwdB", "goals_conceded_per90_pct"])
        self.assertEqual(df.loc["FwdA", "goals_conceded_per90_pct"], 100.0)

    def test_ties_get_average_rank(self):
        pct = percentile_rank(pd.Series([1.0, 1.0, 3.0]))
        self.assertAlmostEqual(pct.iloc[0], pct.iloc[1])
        self.assertEqual(pct.iloc[2], 100.0)

    def test_radar_axes_present_and_bounded(self):
        df = make_frame()
        radar_cols = [c for c in df.columns if c.startswith("radar_")]
        self.assertEqual(len(radar_cols), 8)
        self.assertTrue(((df[radar_cols] >= 0) & (df[radar_cols] <= 100)).all().all())


if __name__ == "__main__":
    unittest.main()


class TestPercentileBounds(unittest.TestCase):
    def test_all_percentiles_within_0_100(self):
        df = make_frame()
        pct_cols = [c for c in df.columns
                    if c.endswith("_pct") and c != "ownership_pct"]
        self.assertTrue(pct_cols)
        self.assertTrue((df[pct_cols] > 0).all().all())
        self.assertTrue((df[pct_cols] <= 100).all().all())

    def test_single_player_in_position_is_100(self):
        self.assertEqual(percentile_rank(pd.Series([5.0])).iloc[0], 100.0)
