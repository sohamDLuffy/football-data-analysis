"""End-to-end run: fetch live FPL data -> score xPts -> ILP + greedy +
sensitivity scenarios -> write optimal_squad.csv, players_scored.csv,
metrics.json and dashboard.html next to the project root.

Usage:  python -m src.main [--budget 100.0] [--horizon 4]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import data as data_mod
from .dashboard import render_dashboard
from .model import HORIZON, eligible_pool, score_players
from .optimiser import solve_greedy, solve_ilp, validate_solution

ROOT = Path(__file__).resolve().parent.parent
SQUAD_COLUMNS = ["name", "full_name", "team", "position", "role", "bench_order",
                 "is_captain", "is_vice_captain", "cost", "xpts_next_gw",
                 "xpts_horizon", "form", "points_per_game", "xgi_per_90",
                 "minutes", "availability", "fixtures"]
SCORED_COLUMNS = ["name", "team", "position", "cost", "status", "availability",
                  "minutes", "minutes_reliability", "form", "points_per_game",
                  "xg_per_90", "xa_per_90", "xgi_per_90", "base_rate_shrunk",
                  "xpts_next_gw", "xpts_horizon", "fixtures"]


def _summary(sol: dict) -> dict:
    return {k: sol[k] for k in ("method", "status", "budget", "cost", "formation",
                                "captain", "vice_captain", "objective_xpts",
                                "xi_xpts_horizon", "captain_xpts_horizon",
                                "bench_xpts_horizon", "xi_plus_captain_xpts",
                                "xi_plus_captain_xpts_next_gw")}


def run(budget: float = 100.0, horizon: int = HORIZON) -> dict:
    live = data_mod.fetch_live()
    bootstrap, fixtures = live["bootstrap"], live["fixtures"]
    current_gw, next_gw = data_mod.current_and_next_gw(bootstrap)
    if next_gw > 38:
        raise RuntimeError(f"season over: next GW would be {next_gw}, "
                           "nothing left to optimise")
    players = score_players(bootstrap, fixtures, next_gw, horizon)
    pool = eligible_pool(players)

    optimal = solve_ilp(pool, budget=budget)
    greedy = solve_greedy(pool, budget=budget)
    haaland = next((p for p in pool if p["name"] == "Haaland"), None)
    scenario_defs = [
        ("Budget £95.0m", dict(budget=95.0)),
        (f"Base £{budget:.1f}m", dict(budget=budget)),
        ("Budget £105.0m", dict(budget=105.0)),
        ("No premium (£12.0m+ excluded)", dict(budget=budget, max_price=11.9)),
    ]
    if haaland:
        scenario_defs.append(("No Haaland", dict(budget=budget,
                                                 exclude_ids={haaland["id"]})))
    scenarios = []
    for label, kwargs in scenario_defs:
        sol = optimal if label.startswith("Base") else solve_ilp(pool, **kwargs)
        scenarios.append({"label": label, **_summary(sol)})

    for name, sol in [("optimal", optimal), ("greedy", greedy)]:
        errors = validate_solution(sol)
        if errors:
            raise RuntimeError(f"{name} solution invalid: {errors}")

    meta = {
        "retrieved_at": live["retrieved_at"],
        "sources": live["sources"],
        "current_gw": current_gw,
        "next_gw": next_gw,
        "horizon": horizon,
        "horizon_end_gw": next_gw + horizon - 1,
        "players_scored": len(players),
        "eligible_pool": len(pool),
        "pool_rule": "status a/d, availability > 0, minutes >= 90",
    }
    metrics = {
        "meta": meta,
        "optimal": _summary(optimal),
        "greedy": _summary(greedy),
        "ilp_vs_greedy": {
            "objective_gap_xpts": round(optimal["objective_xpts"]
                                        - greedy["objective_xpts"], 2),
            "objective_gap_pct": round(100 * (optimal["objective_xpts"]
                                              - greedy["objective_xpts"])
                                       / greedy["objective_xpts"], 2)
            if greedy["objective_xpts"] else 0.0,
            "xi_plus_captain_gap_xpts": round(optimal["xi_plus_captain_xpts"]
                                              - greedy["xi_plus_captain_xpts"], 2),
        },
        "scenarios": scenarios,
        "constraint_validation": {
            "optimal_violations": validate_solution(optimal),
            "greedy_violations": validate_solution(greedy),
        },
        "optimal_squad": [{k: p[k] for k in SQUAD_COLUMNS}
                          for p in optimal["squad"]],
    }

    with open(ROOT / "optimal_squad.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SQUAD_COLUMNS)
        writer.writeheader()
        writer.writerows({k: p[k] for k in SQUAD_COLUMNS}
                         for p in optimal["squad"])
    with open(ROOT / "players_scored.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORED_COLUMNS)
        writer.writeheader()
        writer.writerows({k: p[k] for k in SCORED_COLUMNS} for p in players)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (ROOT / "dashboard.html").write_text(
        render_dashboard(meta, optimal, greedy, scenarios))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=100.0)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    args = parser.parse_args()
    m = run(args.budget, args.horizon)
    meta, opt, grd = m["meta"], m["optimal"], m["greedy"]
    print(f"Data {meta['retrieved_at']} | current GW{meta['current_gw']} | "
          f"optimising GW{meta['next_gw']}-{meta['horizon_end_gw']} | "
          f"pool {meta['eligible_pool']}/{meta['players_scored']}")
    print(f"OPTIMAL {opt['formation']} cost £{opt['cost']:.1f}m captain "
          f"{opt['captain']} (VC {opt['vice_captain']}) objective "
          f"{opt['objective_xpts']:.2f} xPts, XI+captain "
          f"{opt['xi_plus_captain_xpts']:.2f} ({meta['horizon']}GW) / "
          f"{opt['xi_plus_captain_xpts_next_gw']:.2f} (GW{meta['next_gw']})")
    for p in m["optimal_squad"]:
        tag = " (C)" if p["is_captain"] else " (VC)" if p["is_vice_captain"] else ""
        bench = f" bench{p['bench_order']}" if p["role"] == "BENCH" else ""
        print(f"  {p['position']:3} {p['name']:22} {p['team']:3} "
              f"£{p['cost']:4.1f}m  xPts{meta['horizon']}GW "
              f"{p['xpts_horizon']:5.2f}{tag}{bench}")
    print(f"GREEDY  {grd['formation']} cost £{grd['cost']:.1f}m captain "
          f"{grd['captain']} objective {grd['objective_xpts']:.2f} xPts")
    print(f"GAP     +{m['ilp_vs_greedy']['objective_gap_xpts']:.2f} xPts "
          f"(+{m['ilp_vs_greedy']['objective_gap_pct']:.2f}%)")
    for s in m["scenarios"]:
        print(f"  scenario {s['label']:32} cost £{s['cost']:5.1f}m "
              f"{s['formation']} cap {s['captain']:16} objective "
              f"{s['objective_xpts']:.2f}")
    print("Constraints: optimal violations "
          f"{m['constraint_validation']['optimal_violations']}, greedy "
          f"{m['constraint_validation']['greedy_violations']}")


if __name__ == "__main__":
    main()
