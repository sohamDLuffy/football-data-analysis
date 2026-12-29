"""Tests for src/insights.py (filters, tiers, finishing, insights)
plus dashboard-panel presence and committed-data sanity."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.insights import (  # noqa: E402
    chance_tier, filter_shots, finishing_table, generate_insights,
    summarise, tier_breakdown,
)


def shot(player="A", team="T1", xg=0.10, goal=0, body="Right Foot",
         shot_type="Open Play", pattern="Regular Play"):
    return {"player": player, "team": team, "oof_xg": xg, "is_goal": goal,
            "body_part": body, "shot_type": shot_type,
            "play_pattern": pattern}


ROWS = [
    shot("Striker", xg=0.80, goal=1, shot_type="Penalty"),
    shot("Striker", xg=0.40, goal=1),
    shot("Striker", xg=0.05, goal=0, body="Head", pattern="From Corner"),
    shot("Winger", xg=0.20, goal=0, body="Left Foot",
         pattern="From Counter"),
    shot("Winger", xg=0.02, goal=0),
    shot("Mid", team="T2", xg=0.10, goal=1, shot_type="Free Kick",
         pattern="From Free Kick"),
]


class TestTiers(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(chance_tier(0.35), "big chance")
        self.assertEqual(chance_tier(0.349), "good chance")
        self.assertEqual(chance_tier(0.15), "good chance")
        self.assertEqual(chance_tier(0.07), "half chance")
        self.assertEqual(chance_tier(0.03), "low-quality")
        self.assertEqual(chance_tier(0.0), "speculative")

    def test_invalid_xg(self):
        with self.assertRaises(ValueError):
            chance_tier(1.2)

    def test_breakdown_sums_to_total(self):
        tiers = tier_breakdown(ROWS)
        self.assertEqual(sum(t["shots"] for t in tiers), len(ROWS))
        self.assertEqual(sum(t["goals"] for t in tiers), 3)
        self.assertAlmostEqual(sum(t["share_of_shots"] for t in tiers), 1.0, places=3)
        big = tiers[0]
        self.assertEqual((big["tier"], big["shots"], big["goals"]),
                         ("big chance", 2, 2))


class TestFilters(unittest.TestCase):
    def test_defaults_return_everything(self):
        self.assertEqual(len(filter_shots(ROWS)), len(ROWS))

    def test_body_part_and_outcome(self):
        self.assertEqual(len(filter_shots(ROWS, body_part="Head")), 1)
        self.assertEqual(len(filter_shots(ROWS, outcome="goals")), 3)
        self.assertEqual(len(filter_shots(ROWS, outcome="non-goals")), 3)

    def test_situations(self):
        self.assertEqual(len(filter_shots(ROWS, situation="penalty")), 1)
        self.assertEqual(len(filter_shots(ROWS, situation="from corner")), 1)
        self.assertEqual(len(filter_shots(ROWS, situation="counter-attack")), 1)
        self.assertEqual(len(filter_shots(ROWS, situation="open play")), 4)

    def test_xg_bands_are_half_open(self):
        self.assertEqual(len(filter_shots(ROWS, xg_band="big (0.35+)")), 2)
        self.assertEqual(
            len(filter_shots(ROWS, xg_band="speculative (<0.03)")), 1)
        edge = [shot(xg=0.35), shot(xg=0.15)]
        self.assertEqual(len(filter_shots(edge, xg_band="big (0.35+)")), 1)
        self.assertEqual(len(filter_shots(edge, xg_band="good (0.15-0.35)")), 1)

    def test_combined_filters_and_team(self):
        rows = filter_shots(ROWS, body_part="Right Foot", outcome="goals",
                            team="T1")
        self.assertEqual(len(rows), 2)

    def test_unknown_filter_values_fail_loudly(self):
        for kwargs in ({"situation": "kick-off"}, {"xg_band": "huge"},
                       {"outcome": "saved"}):
            with self.assertRaises(ValueError):
                filter_shots(ROWS, **kwargs)


class TestSummariseAndFinishing(unittest.TestCase):
    def test_summarise_empty_is_safe(self):
        s = summarise([])
        self.assertEqual(s["shots"], 0)
        self.assertIsNone(s["xg_per_shot"])
        self.assertIsNone(s["conversion"])

    def test_summarise_numbers(self):
        s = summarise(ROWS)
        self.assertEqual((s["shots"], s["goals"], s["big_chances"]), (6, 3, 2))
        self.assertAlmostEqual(s["xg"], 1.57)
        self.assertAlmostEqual(s["goals_minus_xg"], 1.43)

    def test_finishing_respects_min_shots_and_sorts(self):
        rows = ([shot("Hot", xg=0.10, goal=1)] * 5
                + [shot("Cold", xg=0.30, goal=0)] * 5
                + [shot("Cameo", xg=0.01, goal=1)] * 2)
        table = finishing_table(rows, min_shots=5)
        self.assertEqual([r["player"] for r in table], ["Hot", "Cold"])
        self.assertAlmostEqual(table[0]["goals_minus_xg"], 4.5)
        self.assertAlmostEqual(table[-1]["goals_minus_xg"], -1.5)

    def test_finishing_by_team_and_validation(self):
        table = finishing_table(ROWS, group="team", min_shots=1)
        # T2: 1 goal from 0.10 xG (+0.90) beats T1: 2 from 1.47 (+0.53)
        self.assertEqual(table[0]["team"], "T2")
        with self.assertRaises(ValueError):
            finishing_table(ROWS, group="manager")
        with self.assertRaises(ValueError):
            finishing_table(ROWS, min_shots=0)


class TestInsights(unittest.TestCase):
    def test_empty_set_gives_no_insights(self):
        self.assertEqual(generate_insights([]), [])

    def test_insights_are_computed_from_rows(self):
        rows = ([shot("Hot", xg=0.40, goal=1)] * 20
                + [shot("Cold", xg=0.40, goal=0, body="Head",
                        pattern="From Corner")] * 20
                + [shot("Pen", xg=0.76, goal=1, shot_type="Penalty")] * 5)
        text = " ".join(generate_insights(rows, min_shots=10))
        self.assertIn("45 shots", text)
        self.assertIn("Big chances", text)
        self.assertIn("Headers averaged", text)
        self.assertIn("Hot", text)
        self.assertIn("Excluding 5 penalties", text)
        self.assertIn("not a skill ranking", text)

    def test_filtered_insights_change_with_filter(self):
        pens = filter_shots(ROWS, situation="penalty")
        text = " ".join(generate_insights(pens))
        self.assertIn("1 shots produced 1 goals", text)


class TestDashboardPanel(unittest.TestCase):
    def test_panel_present_labelled_and_in_nav(self):
        html = (ROOT / "dashboard.html").read_text()
        panel = (ROOT / "src" / "dashboard_panel.html").read_text()
        for fragment in (html, panel):
            self.assertIn('id="shot-explorer"', fragment)
            self.assertIn('for="xg-body"', fragment)
            self.assertIn('for="xg-band"', fragment)
            self.assertIn('aria-live="polite"', fragment)
        self.assertIn('href="#shot-explorer"', html)

    def test_embedded_shots_carry_filter_fields(self):
        html = (ROOT / "dashboard.html").read_text()
        # extended SHOTS rows include body part / situation values
        self.assertIn('"Right Foot"', html)
        self.assertIn('"From Corner"', html)


if __name__ == "__main__":
    unittest.main()
