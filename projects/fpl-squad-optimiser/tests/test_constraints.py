"""Constraint-validation tests (stdlib unittest, no extra deps).

Run from the project root:  python -m unittest discover -s tests -v
The CSV/metrics tests validate the committed outputs of the last live run;
the synthetic tests exercise the ILP and validator directly.
"""
import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.optimiser import solve_greedy, solve_ilp, validate_solution  # noqa: E402


def load_csv_squad():
    with open(ROOT / "optimal_squad.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    squad = []
    for i, r in enumerate(rows):
        squad.append({
            "id": i + 1, "name": r["name"], "team": r["team"],
            "position": r["position"], "role": r["role"],
            "bench_order": int(r["bench_order"]) if r["bench_order"] else None,
            "is_captain": r["is_captain"] == "True",
            "is_vice_captain": r["is_vice_captain"] == "True",
            "cost": float(r["cost"]),
            "xpts_horizon": float(r["xpts_horizon"]),
            "xpts_next_gw": float(r["xpts_next_gw"]),
        })
    return {"budget": 100.0, "squad": squad}


def synthetic_pool():
    """Deterministic mini-pool: 4 GK / 10 DEF / 10 MID / 6 FWD, varied prices."""
    pool, pid = [], 0
    for pos, n, base_cost in [("GK", 4, 4.0), ("DEF", 10, 4.0),
                              ("MID", 10, 4.5), ("FWD", 6, 5.0)]:
        for i in range(n):
            pid += 1
            pool.append({
                "id": pid, "name": f"{pos}{i}", "team": f"T{pid % 8}",
                "position": pos, "cost": round(base_cost + 0.5 * i, 1),
                "xpts_horizon": 8.0 + 1.7 * i, "xpts_next_gw": 2.0 + 0.4 * i,
            })
    return pool


class TestCommittedOutputs(unittest.TestCase):
    def test_optimal_squad_csv_is_legal(self):
        self.assertEqual(validate_solution(load_csv_squad()), [])

    def test_metrics_agree_with_csv(self):
        metrics = json.loads((ROOT / "metrics.json").read_text())
        squad = load_csv_squad()["squad"]
        self.assertAlmostEqual(sum(p["cost"] for p in squad),
                               metrics["optimal"]["cost"], places=1)
        self.assertLessEqual(metrics["optimal"]["cost"], 100.0)
        self.assertEqual(metrics["constraint_validation"]
                         ["optimal_violations"], [])
        self.assertGreater(metrics["optimal"]["objective_xpts"],
                           metrics["greedy"]["objective_xpts"])
        budgets = {s["label"]: s["objective_xpts"]
                   for s in metrics["scenarios"]}
        self.assertLessEqual(budgets["Budget £95.0m"],
                             metrics["optimal"]["objective_xpts"])
        self.assertLessEqual(metrics["optimal"]["objective_xpts"],
                             budgets["Budget £105.0m"])


class TestOptimiserSynthetic(unittest.TestCase):
    def test_ilp_solution_is_legal_and_beats_greedy(self):
        pool = synthetic_pool()
        ilp, greedy = solve_ilp(pool, budget=100.0), solve_greedy(pool, 100.0)
        self.assertEqual(validate_solution(ilp), [])
        self.assertEqual(validate_solution(greedy), [])
        self.assertGreaterEqual(ilp["objective_xpts"], greedy["objective_xpts"])

    def test_tighter_budget_never_scores_more(self):
        pool = synthetic_pool()
        tight = solve_ilp(pool, budget=80.0)
        loose = solve_ilp(pool, budget=100.0)
        self.assertLessEqual(tight["cost"], 80.0)
        self.assertLessEqual(tight["objective_xpts"], loose["objective_xpts"])

    def test_max_price_excludes_premium(self):
        sol = solve_ilp(synthetic_pool(), budget=100.0, max_price=6.5)
        self.assertTrue(all(p["cost"] <= 6.5 for p in sol["squad"]))
        self.assertEqual(validate_solution(sol), [])

    def test_validator_catches_violations(self):
        sol = solve_ilp(synthetic_pool(), budget=100.0)
        sol["squad"][0]["cost"] = 60.0                     # blow the budget
        sol["squad"][1]["is_captain"] = True               # two captains
        errors = validate_solution(sol)
        self.assertTrue(any("budget" in e for e in errors), errors)
        self.assertTrue(any("captains" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
