"""Planner + constraint tests: lock/ban/captain/formation, captain ranking,
chip advice, user-squad validation, scenario comparison, dashboard features.

Run from the project root:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.main import resolve_names  # noqa: E402
from src.optimiser import (parse_formation, solve_greedy, solve_ilp,  # noqa: E402
                           validate_solution)
from src.planner import (captain_ranking, chip_planner,  # noqa: E402
                         compare_scenarios, validate_user_squad)
from tests.test_constraints import synthetic_pool  # noqa: E402


def squad_player(pid, pos, role="XI", **kw):
    p = {"id": pid, "name": f"P{pid}", "team": f"T{pid % 8}", "position": pos,
         "role": role, "cost": 5.0, "xpts_next_gw": 5.0, "xpts_horizon": 20.0,
         "form": 5.0, "availability": 1.0, "fixtures": "GW18 vAAA (FDR3)",
         "is_captain": False, "is_vice_captain": False,
         "bench_order": None}
    p.update(kw)
    return p


def legal_squad():
    sol = solve_ilp(synthetic_pool(), budget=100.0)
    for p in sol["squad"]:
        p.setdefault("availability", 1.0)
        p.setdefault("fixtures", "GW18 vAAA (FDR3)")
        p.setdefault("form", 5.0)
    return sol


class TestLockBanCaptainFormation(unittest.TestCase):
    def test_ilp_lock_ban_captain_formation(self):
        pool = synthetic_pool()
        cheapest_gk = min((p for p in pool if p["position"] == "GK"),
                          key=lambda p: p["xpts_horizon"])
        star_mid = max((p for p in pool if p["position"] == "MID"),
                       key=lambda p: p["xpts_horizon"])
        banned = max(pool, key=lambda p: p["xpts_horizon"])
        sol = solve_ilp(pool, budget=100.0, lock_ids={cheapest_gk["id"]},
                        ban_ids={banned["id"]}, captain_id=star_mid["id"],
                        formation="3-5-2")
        ids = {p["id"] for p in sol["squad"]}
        self.assertIn(cheapest_gk["id"], ids)
        self.assertNotIn(banned["id"], ids)
        self.assertEqual(sol["captain"], star_mid["name"])
        self.assertEqual(sol["formation"], "3-5-2")
        self.assertEqual(validate_solution(sol), [])

    def test_greedy_respects_lock_ban_captain_formation(self):
        pool = synthetic_pool()
        lock = min(pool, key=lambda p: p["xpts_horizon"])
        banned = max(pool, key=lambda p: p["xpts_horizon"])
        captain = max((p for p in pool if p["position"] == "FWD"),
                      key=lambda p: p["xpts_horizon"])
        sol = solve_greedy(pool, budget=100.0, lock_ids={lock["id"]},
                           ban_ids={banned["id"]}, captain_id=captain["id"],
                           formation="4-4-2")
        ids = {p["id"] for p in sol["squad"]}
        self.assertIn(lock["id"], ids)
        self.assertNotIn(banned["id"], ids)
        self.assertEqual(sol["captain"], captain["name"])
        self.assertEqual(sol["formation"], "4-4-2")
        self.assertEqual(validate_solution(sol), [])

    def test_invalid_constraints_raise_clearly(self):
        pool = synthetic_pool()
        with self.assertRaises(ValueError):      # lock + ban same player
            solve_ilp(pool, lock_ids={1}, ban_ids={1})
        with self.assertRaises(ValueError):      # unknown id
            solve_ilp(pool, lock_ids={99999})
        with self.assertRaises(ValueError):      # banned captain
            solve_ilp(pool, ban_ids={2}, captain_id=2)
        gks = [p["id"] for p in pool if p["position"] == "GK"][:3]
        with self.assertRaises(ValueError):      # 3 locked GK > quota 2
            solve_ilp(pool, lock_ids=set(gks))
        for bad in ("3-5", "2-5-3", "3-5-3", "abc", "3/5/2"):
            with self.assertRaises(ValueError, msg=bad):
                parse_formation(bad)
        self.assertEqual(parse_formation("3-5-2"),
                         {"GK": 1, "DEF": 3, "MID": 5, "FWD": 2})
        self.assertIsNone(parse_formation(None))

    def test_resolve_names(self):
        pool = synthetic_pool()
        self.assertEqual(resolve_names(pool, ["gk0", " MID1 "]),
                         {pool[0]["id"],
                          next(p["id"] for p in pool if p["name"] == "MID1")})
        with self.assertRaises(ValueError):
            resolve_names(pool, ["Nobody"])
        dup = pool + [dict(pool[0], id=9999)]
        with self.assertRaises(ValueError):
            resolve_names(dup, [pool[0]["name"]])


class TestCaptainRanking(unittest.TestCase):
    def test_ranking_roles_and_availability_discount(self):
        squad = [squad_player(1, "FWD", xpts_next_gw=7.0, form=9.0),
                 squad_player(2, "MID", xpts_next_gw=7.0, form=9.0,
                              availability=0.25),
                 squad_player(3, "MID", xpts_next_gw=6.0),
                 squad_player(4, "DEF", role="BENCH", xpts_next_gw=9.0)]
        ranking = captain_ranking(squad)
        self.assertEqual([r["name"] for r in ranking], ["P1", "P3", "P2"])
        self.assertEqual(ranking[0]["role_suggestion"], "captain")
        self.assertEqual(ranking[1]["role_suggestion"], "vice_captain")
        self.assertTrue(any("availability" in r for r in ranking[2]["reasons"]))
        with self.assertRaises(ValueError):
            captain_ranking(squad, metric="points")


class TestChipPlanner(unittest.TestCase):
    def advice(self, squad, **kw):
        return {a["chip"]: a for a in chip_planner(squad, **kw)}

    def test_healthy_squad_holds_wildcard_freehit(self):
        a = self.advice(legal_squad()["squad"], free_transfers=1, bank_m=0.2)
        self.assertEqual(a["wildcard"]["verdict"], "hold")
        self.assertEqual(a["free_hit"]["verdict"], "hold")
        self.assertTrue(all(x["reasons"] for x in a.values()))

    def test_crisis_squad_wildcard_and_freehit(self):
        squad = legal_squad()["squad"]
        xi = [p for p in squad if p["role"] == "XI"]
        for p in xi[:3]:
            p["availability"] = 0.0
        for p in xi[3:5]:
            p["fixtures"] = "GW18 BLANK; GW19 vAAA (FDR3)"
        a = self.advice(squad, free_transfers=1)
        self.assertIn(a["wildcard"]["verdict"], ("consider", "play"))
        self.assertIn(a["free_hit"]["verdict"], ("consider", "play"))
        # ...but with enough free transfers the wildcard is saved
        a2 = self.advice(squad, free_transfers=5)
        self.assertLess(a2["wildcard"]["score"], a["wildcard"]["score"])

    def test_bench_boost_and_triple_captain_thresholds(self):
        squad = legal_squad()["squad"]
        for p in squad:
            if p["role"] == "BENCH":
                p["xpts_next_gw"] = 4.5          # bench = 18.0 -> play
            if p["role"] == "XI":
                p["xpts_next_gw"] = 5.0
        xi = [p for p in squad if p["role"] == "XI"]
        xi[0]["xpts_next_gw"] = 8.5              # elite captain -> play
        a = self.advice(squad)
        self.assertEqual(a["bench_boost"]["verdict"], "play")
        self.assertEqual(a["triple_captain"]["verdict"], "play")
        for p in squad:
            p["xpts_next_gw"] = 2.0              # weak bench + captain
        a = self.advice(squad)
        self.assertEqual(a["bench_boost"]["verdict"], "hold")
        self.assertEqual(a["triple_captain"]["verdict"], "hold")

    def test_unavailable_chip_reported(self):
        a = self.advice(legal_squad()["squad"], chips_available={"wildcard"})
        self.assertEqual(a["bench_boost"]["verdict"], "unavailable")
        self.assertEqual(a["bench_boost"]["score"], 0)


class TestValidateUserSquad(unittest.TestCase):
    def test_legal_squad_passes_and_violations_are_named(self):
        sol = legal_squad()
        self.assertEqual(validate_user_squad(sol["squad"], budget=100.0), [])
        squad = [dict(p) for p in sol["squad"]]
        squad[0]["cost"] = 60.0
        errors = validate_user_squad(squad, budget=100.0)
        self.assertTrue(any("exceeds budget" in e for e in errors), errors)

    def test_lock_ban_captain_formation_team_quota(self):
        sol = legal_squad()
        squad = sol["squad"]
        errors = validate_user_squad(
            squad, lock_ids={99999}, ban_ids={squad[0]["id"]},
            captain_id=88888)
        self.assertTrue(any("locked" in e for e in errors), errors)
        self.assertTrue(any("banned" in e for e in errors), errors)
        self.assertTrue(any("captain" in e for e in errors), errors)
        other = "3-5-2" if sol["formation"] != "3-5-2" else "4-4-2"
        errors = validate_user_squad(squad, formation=other)
        self.assertTrue(any("formation" in e for e in errors), errors)
        with self.assertRaises(ValueError):
            validate_user_squad(squad, formation="9-9-9")
        partial = [squad_player(i, "DEF", team="AAA") for i in range(1, 7)]
        errors = validate_user_squad(partial)   # 6 DEF, 6 from one club
        self.assertTrue(any("quota" in e for e in errors), errors)
        self.assertTrue(any("per club" in e for e in errors), errors)
        dup = [squad_player(1, "GK"), squad_player(1, "GK")]
        self.assertTrue(any("duplicate" in e
                            for e in validate_user_squad(dup)))


class TestCompareScenarios(unittest.TestCase):
    def test_deltas_best_and_empty(self):
        scenarios = [
            {"label": "Budget £95.0m", "cost": 94.7, "formation": "4-3-3",
             "captain": "A", "objective_xpts": 268.23},
            {"label": "Base £100.0m", "cost": 99.8, "formation": "3-4-3",
             "captain": "A", "objective_xpts": 271.38},
            {"label": "Budget £105.0m", "cost": 105.0, "formation": "4-3-3",
             "captain": "A", "objective_xpts": 272.43},
        ]
        cmp = compare_scenarios(scenarios)
        self.assertEqual(cmp["base"], "Base £100.0m")
        self.assertEqual(cmp["best"], "Budget £105.0m")
        rows = {r["label"]: r for r in cmp["rows"]}
        self.assertAlmostEqual(rows["Budget £95.0m"]["delta_vs_base"], -3.15)
        self.assertAlmostEqual(
            rows["Budget £105.0m"]["xpts_per_extra_million"],
            round(1.05 / 5.2, 2))
        self.assertIsNone(rows["Base £100.0m"]["xpts_per_extra_million"])
        self.assertEqual(compare_scenarios([]),
                         {"base": None, "best": None, "rows": []})


class TestDashboardFeatures(unittest.TestCase):
    def test_dashboard_planner_chips_scenarios_a11y(self):
        from src.dashboard import render_dashboard
        sol = legal_squad()
        meta = {"retrieved_at": "2026-12-27", "current_gw": 17, "next_gw": 18,
                "horizon": 4, "horizon_end_gw": 21}
        greedy = {k: sol[k] for k in ("cost", "formation", "captain",
                                      "objective_xpts", "xi_plus_captain_xpts",
                                      "xi_plus_captain_xpts_next_gw")}
        greedy["method"] = "Greedy"
        scenarios = [{"label": "Base £100.0m", "cost": sol["cost"],
                      "formation": sol["formation"], "captain": sol["captain"],
                      "objective_xpts": sol["objective_xpts"],
                      "xi_plus_captain_xpts": sol["xi_plus_captain_xpts"]}]
        html = render_dashboard(meta, sol, greedy, scenarios,
                                pool=synthetic_pool())
        for marker in ('id="planner"', 'id="chip-advice"', 'id="captain-list"',
                       'id="scen-diff"', 'id="pool-table"', "data-lock",
                       "data-ban", "aria-pressed", 'aria-live="polite"',
                       "Skip to main content", "prefers-reduced-motion",
                       "<noscript>", 'id="app-error"', "python -m src.main",
                       "--lock", "Copy command"):
            self.assertIn(marker, html, marker)


if __name__ == "__main__":
    unittest.main()
