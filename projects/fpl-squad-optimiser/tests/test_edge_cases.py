"""Edge-case tests for the xPts model, optimiser and validator.

Run from the project root:  python -m unittest discover -s tests -v
"""
import copy
import csv
import json
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import availability, eligible_pool, score_players  # noqa: E402
from src.optimiser import solve_greedy, solve_ilp, validate_solution  # noqa: E402
from tests.test_constraints import synthetic_pool  # noqa: E402


def element(pid, pos=3, **kw):
    e = dict(id=pid, web_name=f"P{pid}", first_name="F", second_name="S",
             team=1, element_type=pos, can_select=True, now_cost=50,
             total_points=0, minutes=900, form="5.0", points_per_game="5.0",
             expected_goals_per_90="0.2", expected_assists_per_90="0.1",
             clean_sheets_per_90="0.3", saves_per_90="0.0",
             expected_goal_involvements_per_90="0.3",
             selected_by_percent="1.0", status="a",
             chance_of_playing_next_round=None)
    e.update(kw)
    return e


def bootstrap(elements):
    return {"teams": [{"id": 1, "short_name": "AAA"},
                      {"id": 2, "short_name": "BBB"}],
            "elements": elements}


# GW18 single, GW19 double for team 1, GW20 blank, GW21 single.
FIXTURES = [
    {"event": 18, "team_h": 1, "team_a": 2,
     "team_h_difficulty": 2, "team_a_difficulty": 4},
    {"event": 19, "team_h": 2, "team_a": 1,
     "team_h_difficulty": 3, "team_a_difficulty": 3},
    {"event": 19, "team_h": 1, "team_a": 2,
     "team_h_difficulty": 5, "team_a_difficulty": 1},
    {"event": 21, "team_h": 1, "team_a": 2,
     "team_h_difficulty": 3, "team_a_difficulty": 3},
    {"event": None, "team_h": 1, "team_a": 2,
     "team_h_difficulty": 3, "team_a_difficulty": 3},
]


class TestAvailability(unittest.TestCase):
    def test_chance_and_status_fallback(self):
        self.assertEqual(availability(
            {"chance_of_playing_next_round": 75, "status": "d"}), 0.75)
        self.assertEqual(availability(
            {"chance_of_playing_next_round": None, "status": "d"}), 0.75)
        self.assertEqual(availability(
            {"chance_of_playing_next_round": None, "status": "i"}), 0.0)
        self.assertEqual(availability(
            {"chance_of_playing_next_round": 0, "status": "a"}), 0.0)

    def test_clamped_and_malformed_chance(self):
        self.assertEqual(availability(
            {"chance_of_playing_next_round": 150}), 1.0)
        self.assertEqual(availability(
            {"chance_of_playing_next_round": -10}), 0.0)
        # String chance (as other API numeric fields arrive) must not crash.
        self.assertEqual(availability(
            {"chance_of_playing_next_round": "75"}), 0.75)
        # Garbage chance falls back to status instead of raising.
        self.assertEqual(availability(
            {"chance_of_playing_next_round": "abc", "status": "d"}), 0.75)


class TestScorePlayers(unittest.TestCase):
    def test_blank_and_double_gameweeks(self):
        p = score_players(bootstrap([element(1)]), FIXTURES, 18, 4)[0]
        self.assertEqual(p["xpts_by_gw"][20], 0.0)          # blank GW
        self.assertGreater(p["xpts_by_gw"][19],
                           p["xpts_by_gw"][18])             # double GW sums
        self.assertAlmostEqual(p["xpts_horizon"],
                               sum(p["xpts_by_gw"].values()), places=3)
        self.assertIn("GW20 BLANK", p["fixtures"])

    def test_doubtful_discount_recovers(self):
        fit = score_players(bootstrap([element(1)]), FIXTURES, 18, 4)[0]
        doubt = score_players(
            bootstrap([element(1, status="d",
                               chance_of_playing_next_round=25)]),
            FIXTURES, 18, 4)[0]
        # Next GW scaled by 0.25; later GWs by 0.5 + 0.5*0.25 = 0.625.
        self.assertAlmostEqual(doubt["xpts_by_gw"][18],
                               0.25 * fit["xpts_by_gw"][18], places=2)
        self.assertAlmostEqual(doubt["xpts_by_gw"][21],
                               0.625 * fit["xpts_by_gw"][21], places=2)

    def test_nan_and_garbage_inputs_do_not_poison_xpts(self):
        p = score_players(
            bootstrap([element(1, form="nan", points_per_game=None,
                               expected_goals_per_90="abc")]),
            FIXTURES, 18, 4)[0]
        self.assertTrue(math.isfinite(p["xpts_horizon"]))

    def test_invalid_horizon_raises_clearly(self):
        for horizon in (0, -1):
            with self.assertRaises(ValueError):
                score_players(bootstrap([element(1)]), FIXTURES, 18, horizon)

    def test_unknown_element_type_skipped_not_crash(self):
        players = score_players(
            bootstrap([element(1), element(2, pos=5)]), FIXTURES, 18, 4)
        self.assertEqual([p["id"] for p in players], [1])

    def test_eligible_pool_boundaries(self):
        mk = lambda **kw: {"status": "a", "availability": 1.0,
                           "minutes": 90, **kw}
        self.assertEqual(len(eligible_pool([mk()])), 1)          # 90 min in
        self.assertEqual(len(eligible_pool([mk(minutes=89)])), 0)
        self.assertEqual(len(eligible_pool(
            [mk(status="d", availability=0.25)])), 1)            # doubtful in
        self.assertEqual(len(eligible_pool(
            [mk(status="i", availability=0.5)])), 0)             # injured out
        self.assertEqual(len(eligible_pool(
            [mk(availability=0.0)])), 0)


class TestOptimiserEdges(unittest.TestCase):
    def test_infeasible_and_empty_pool_raise(self):
        with self.assertRaises(RuntimeError):
            solve_ilp(synthetic_pool(), budget=10.0)
        with self.assertRaises(RuntimeError):
            solve_ilp([], budget=100.0)
        with self.assertRaises(RuntimeError):
            solve_greedy(synthetic_pool(), budget=10.0)

    def test_duplicate_ids_rejected_clearly(self):
        pool = synthetic_pool()
        with self.assertRaises(ValueError):
            solve_ilp(pool + pool[:3], budget=100.0)

    def test_greedy_survives_club_blocked_fillers(self):
        # Regression: the budget-feasibility lookahead used to ignore the
        # max-3-per-club rule, so greedy painted itself into a corner and
        # raised on this feasible pool (14/15 filled) where ILP succeeds.
        rng = random.Random(7)
        pool = None
        for _ in range(4):  # trial 3 is the failing case
            pool, pid = [], 0
            for pos, n in [("GK", 6), ("DEF", 16), ("MID", 16), ("FWD", 8)]:
                for i in range(n):
                    pid += 1
                    pool.append({
                        "id": pid, "name": f"{pos}{i}",
                        "team": f"T{rng.randrange(8)}", "position": pos,
                        "cost": round(rng.uniform(3.5, 13), 1),
                        "xpts_horizon": round(rng.uniform(0, 30), 2),
                        "xpts_next_gw": 2.0})
        greedy = solve_greedy(pool, budget=100.0)
        self.assertEqual(validate_solution(greedy), [])
        self.assertGreaterEqual(
            solve_ilp(pool, budget=100.0)["objective_xpts"],
            greedy["objective_xpts"])

    def test_validator_catches_vice_and_bench_gk(self):
        sol = solve_ilp(synthetic_pool(), budget=100.0)
        self.assertEqual(validate_solution(sol), [])

        no_vc = copy.deepcopy(sol)
        for p in no_vc["squad"]:
            p["is_vice_captain"] = False
        self.assertTrue(any("vice-captain" in e
                            for e in validate_solution(no_vc)))

        swapped = copy.deepcopy(sol)
        bench = sorted((p for p in swapped["squad"]
                        if p["role"] == "BENCH"),
                       key=lambda p: p["bench_order"])
        bench[0]["bench_order"], bench[1]["bench_order"] = \
            bench[1]["bench_order"], bench[0]["bench_order"]
        self.assertTrue(any("reserve GK" in e
                            for e in validate_solution(swapped)))

        # Malformed bench_order is reported, not a sorting TypeError.
        malformed = copy.deepcopy(sol)
        next(p for p in malformed["squad"]
             if p["role"] == "BENCH")["bench_order"] = None
        self.assertTrue(any("bench order" in e
                            for e in validate_solution(malformed)))


class TestCommittedObjective(unittest.TestCase):
    def test_objective_recomputed_from_csv(self):
        with open(ROOT / "optimal_squad.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        metrics = json.loads((ROOT / "metrics.json").read_text())
        xi = [r for r in rows if r["role"] == "XI"]
        bench = [r for r in rows if r["role"] == "BENCH"]
        captain = next(r for r in rows if r["is_captain"] == "True")
        vice = next(r for r in rows if r["is_vice_captain"] == "True")
        self.assertEqual(captain["role"], "XI")
        self.assertEqual(vice["role"], "XI")
        self.assertNotEqual(captain["name"], vice["name"])
        self.assertEqual(
            next(r for r in bench if r["bench_order"] == "1")["position"],
            "GK")
        objective = (sum(float(r["xpts_horizon"]) for r in xi)
                     + float(captain["xpts_horizon"])
                     + 0.15 * sum(float(r["xpts_horizon"]) for r in bench))
        self.assertAlmostEqual(objective,
                               metrics["optimal"]["objective_xpts"],
                               places=2)
        # Sensitivity monotonicity: 105 >= 100 >= 95.
        scen = {s["label"]: s["objective_xpts"]
                for s in metrics["scenarios"]}
        self.assertGreaterEqual(scen["Budget £105.0m"],
                                scen["Base £100.0m"])
        self.assertGreaterEqual(scen["Base £100.0m"],
                                scen["Budget £95.0m"])


if __name__ == "__main__":
    unittest.main()
