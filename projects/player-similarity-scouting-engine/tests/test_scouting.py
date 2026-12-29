"""Tests for src/scouting.py (role-fit, filters, comparison, shortlist)
plus dashboard-panel presence."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.scouting import (  # noqa: E402
    RADAR_AXES, Shortlist, best_role, compare_players, filter_players,
    role_fit, value_per_million,
)

# radar order: Finishing, Creation, Influence, Bonus, Defensive, Solidity,
# Availability, Output
FINISHER = {"name": "Fin", "team": "AAA", "position": "FWD", "price": 8.0,
            "minutes": 1400, "points_per90": 6.4, "archetype": "Finishers",
            "radar": [95, 40, 80, 90, 30, 50, 90, 92]}
CREATOR = {"name": "Cre", "team": "BBB", "position": "MID", "price": 7.0,
           "minutes": 1200, "points_per90": 5.6, "archetype": "Creators",
           "radar": [55, 96, 88, 70, 45, 55, 85, 80]}
ANCHOR = {"name": "Anc", "team": "CCC", "position": "DEF", "price": 4.5,
          "minutes": 1500, "points_per90": 3.6, "archetype": "Anchors",
          "radar": [20, 30, 70, 40, 94, 90, 95, 35]}
POOL = [FINISHER, CREATOR, ANCHOR]


class TestRoleFit(unittest.TestCase):
    def test_finisher_scores_high_as_finisher_low_as_anchor(self):
        fit = role_fit(FINISHER, "Penalty-box finisher")
        self.assertGreater(fit["score"], 85)
        self.assertEqual(fit["band"], "elite fit")
        self.assertEqual(fit["drivers"][0]["axis"], "Finishing")
        self.assertLess(role_fit(FINISHER, "Defensive anchor")["score"], 60)

    def test_weights_sum_to_one_so_score_is_percentile_like(self):
        perfect = {**FINISHER, "radar": [100] * 8}
        self.assertEqual(role_fit(perfect, "Creator / playmaker")["score"],
                         100.0)

    def test_best_role_matches_profile(self):
        self.assertEqual(best_role(CREATOR)["role"], "Creator / playmaker")
        self.assertIn(best_role(ANCHOR)["role"],
                      ("Defensive anchor", "Clean-sheet defender"))

    def test_unknown_role_and_missing_radar_raise(self):
        with self.assertRaises(ValueError):
            role_fit(FINISHER, "False nine")
        with self.assertRaises(ValueError):
            role_fit({k: v for k, v in FINISHER.items() if k != "radar"},
                     "Penalty-box finisher")
        with self.assertRaises(ValueError):
            role_fit({**FINISHER, "radar": [101] * 8},
                     "Penalty-box finisher")


class TestFiltersAndValue(unittest.TestCase):
    def test_value_per_million(self):
        self.assertEqual(value_per_million(FINISHER), 0.8)
        self.assertIsNone(value_per_million({**FINISHER, "price": 0}))

    def test_price_minutes_position_filters(self):
        self.assertEqual([p["name"] for p in
                          filter_players(POOL, max_price=7.0)],
                         ["Cre", "Anc"])
        self.assertEqual([p["name"] for p in
                          filter_players(POOL, min_minutes=1450)], ["Anc"])
        self.assertEqual([p["name"] for p in
                          filter_players(POOL, position="MID")], ["Cre"])

    def test_role_fit_filter_excludes_missing_radar(self):
        no_radar = {k: v for k, v in CREATOR.items() if k != "radar"}
        out = filter_players([FINISHER, no_radar],
                             role="Penalty-box finisher", min_role_fit=80)
        self.assertEqual([p["name"] for p in out], ["Fin"])
        self.assertIn("role_fit", out[0])

    def test_min_value_filter(self):
        # Fin 6.4/8=0.80, Cre 5.6/7=0.80, Anc 3.6/4.5=0.80 pts/90 per £m
        out = filter_players(POOL, min_value=0.79)
        self.assertEqual({p["name"] for p in out}, {"Fin", "Cre", "Anc"})
        self.assertEqual(filter_players(POOL, min_value=0.81), [])


class TestCompare(unittest.TestCase):
    def test_axis_deltas_and_leaders(self):
        cmp_ = compare_players(FINISHER, CREATOR)
        self.assertEqual(len(cmp_["axes"]), len(RADAR_AXES))
        finishing = cmp_["axes"][0]
        self.assertEqual(finishing["delta"], 40)
        self.assertEqual(finishing["leader"], "Fin")
        creation = cmp_["axes"][1]
        self.assertEqual(creation["leader"], "Cre")
        self.assertEqual(cmp_["price_delta"], 1.0)
        self.assertFalse(cmp_["same_position"])
        self.assertIn("not like-for-like", cmp_["note"])

    def test_same_position_note(self):
        other = {**FINISHER, "name": "Fin2", "team": "DDD"}
        self.assertIn("like-for-like",
                      compare_players(FINISHER, other)["note"])


class TestShortlist(unittest.TestCase):
    def test_add_dedupes_by_name_and_team(self):
        sl = Shortlist()
        self.assertTrue(sl.add(FINISHER))
        self.assertFalse(sl.add(FINISHER))          # duplicate rejected
        same_name = {**FINISHER, "team": "ZZZ"}     # different player
        self.assertTrue(sl.add(same_name))
        self.assertEqual(len(sl), 2)
        self.assertIn(FINISHER, sl)

    def test_add_enriches_role_fit_and_value(self):
        sl = Shortlist()
        sl.add(CREATOR, role="Creator / playmaker")
        entry = sl.items()[0]
        self.assertGreater(entry["role_fit"], 80)
        self.assertEqual(entry["role"], "Creator / playmaker")
        self.assertEqual(entry["value_per_million"], 0.8)

    def test_remove_and_clear(self):
        sl = Shortlist()
        sl.add(FINISHER); sl.add(ANCHOR)
        self.assertTrue(sl.remove("Fin", "AAA"))
        self.assertFalse(sl.remove("Fin", "AAA"))
        sl.clear()
        self.assertEqual(len(sl), 0)

    def test_export_csv_and_json(self):
        sl = Shortlist()
        sl.add({**FINISHER, "name": "Fin, Jr"}, role="Penalty-box finisher")
        csv_text = sl.to_csv()
        self.assertIn("name,team,position,price", csv_text)
        self.assertIn('"Fin, Jr"', csv_text)        # quoting survives
        data = json.loads(sl.to_json())
        self.assertEqual(data[0]["name"], "Fin, Jr")
        self.assertEqual(data[0]["role"], "Penalty-box finisher")

    def test_empty_exports_are_valid(self):
        sl = Shortlist()
        self.assertEqual(json.loads(sl.to_json()), [])
        self.assertTrue(sl.to_csv().startswith("name,team"))

    def test_entry_without_team_rejected(self):
        with self.assertRaises(ValueError):
            Shortlist().add({"name": "NoTeam"})


class TestDashboardPanel(unittest.TestCase):
    def test_panel_present_labelled_and_in_nav(self):
        html = (ROOT / "dashboard.html").read_text()
        panel = (ROOT / "src" / "dashboard_panel.html").read_text()
        for fragment in (html, panel):
            self.assertIn('id="scout-shortlist"', fragment)
            self.assertIn('for="sc-role"', fragment)
            self.assertIn('id="sc-export-csv"', fragment)
            self.assertIn('aria-live="polite"', fragment)
        self.assertIn('href="#scout-shortlist"', html)


if __name__ == "__main__":
    unittest.main()
