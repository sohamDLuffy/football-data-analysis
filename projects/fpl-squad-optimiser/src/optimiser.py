"""Integer-programming squad optimiser (PuLP / CBC) + greedy baseline.

Decision variables (all binary), per player i in the eligible pool:
    s_i  in the 15-man squad
    x_i  in the starting XI
    c_i  captain (scores double)

Objective (xPts over the model horizon, see model.py):
    maximise  sum_i x_i * xpts_i            (starting XI)
            + sum_i c_i * xpts_i            (captain double)
            + BENCH_WEIGHT * sum_i (s_i - x_i) * xpts_i
    The bench term (0.15) values cover for rotation/injury without letting
    bench strength cannibalise the XI budget. The captain term assumes the
    same captain across the horizon - a stated simplification.

Constraints (official FPL rules):
    sum s_i = 15;  GK 2, DEF 5, MID 5, FWD 3
    sum cost_i * s_i <= budget            (default GBP 100.0m)
    per club: sum s_i <= 3
    sum x_i = 11;  x_i <= s_i
    formation: GK = 1, DEF 3-5, MID 2-5, FWD 1-3
    sum c_i = 1;   c_i <= x_i
Optional: max_price (exclude premium players) for sensitivity analysis.
"""
from __future__ import annotations

import itertools

import pulp

SQUAD_QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
FORMATION_BOUNDS = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
BENCH_WEIGHT = 0.15
MAX_PER_TEAM = 3


def _finalise(squad: list[dict], xi_ids: set[int], captain_id: int,
              budget: float, method: str, status: str = "Optimal") -> dict:
    """Attach role/bench order and compute summary numbers for a solution."""
    squad = [dict(p) for p in squad]
    for p in squad:
        p["role"] = "XI" if p["id"] in xi_ids else "BENCH"
        p["is_captain"] = p["id"] == captain_id
    # Bench order: reserve GK first (FPL convention), then outfield bench by
    # descending xPts - the order auto-subs would ideally come on.
    bench = [p for p in squad if p["role"] == "BENCH"]
    bench_sorted = sorted(bench, key=lambda p: (p["position"] != "GK", -p["xpts_horizon"]))
    for i, p in enumerate(bench_sorted, start=1):
        p["bench_order"] = i
    for p in squad:
        p.setdefault("bench_order", None)
    # Vice-captain: best XI player who is not captain.
    xi = [p for p in squad if p["role"] == "XI"]
    vice = max((p for p in xi if not p["is_captain"]), key=lambda p: p["xpts_horizon"])
    for p in squad:
        p["is_vice_captain"] = p["id"] == vice["id"]

    pos_order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    squad.sort(key=lambda p: (p["role"] != "XI", pos_order[p["position"]],
                              -p["xpts_horizon"]))
    formation = "-".join(str(sum(1 for p in xi if p["position"] == pos))
                         for pos in ("DEF", "MID", "FWD"))
    xi_xpts = sum(p["xpts_horizon"] for p in xi)
    captain = next(p for p in squad if p["is_captain"])
    bench_xpts = sum(p["xpts_horizon"] for p in bench)
    return {
        "method": method,
        "status": status,
        "budget": budget,
        "squad": squad,
        "formation": formation,
        "captain": captain["name"],
        "vice_captain": vice["name"],
        "cost": round(sum(p["cost"] for p in squad), 1),
        "xi_xpts_horizon": round(xi_xpts, 2),
        "captain_xpts_horizon": round(captain["xpts_horizon"], 2),
        "bench_xpts_horizon": round(bench_xpts, 2),
        "objective_xpts": round(xi_xpts + captain["xpts_horizon"]
                                + BENCH_WEIGHT * bench_xpts, 2),
        "xi_plus_captain_xpts": round(xi_xpts + captain["xpts_horizon"], 2),
        "xi_plus_captain_xpts_next_gw": round(
            sum(p["xpts_next_gw"] for p in xi) + captain["xpts_next_gw"], 2),
    }


def solve_ilp(pool: list[dict], budget: float = 100.0,
              max_price: float | None = None,
              exclude_ids: set[int] | None = None) -> dict:
    """Solve the squad ILP to optimality with CBC. Raises if infeasible."""
    players = [p for p in pool
               if (max_price is None or p["cost"] <= max_price)
               and p["id"] not in (exclude_ids or set())]
    if len({p["id"] for p in players}) != len(players):
        raise ValueError("pool contains duplicate player ids")
    prob = pulp.LpProblem("fpl_squad", pulp.LpMaximize)
    s = {p["id"]: pulp.LpVariable(f"s_{p['id']}", cat="Binary") for p in players}
    x = {p["id"]: pulp.LpVariable(f"x_{p['id']}", cat="Binary") for p in players}
    c = {p["id"]: pulp.LpVariable(f"c_{p['id']}", cat="Binary") for p in players}

    prob += pulp.lpSum(
        x[p["id"]] * p["xpts_horizon"] + c[p["id"]] * p["xpts_horizon"]
        + BENCH_WEIGHT * (s[p["id"]] - x[p["id"]]) * p["xpts_horizon"]
        for p in players)

    prob += pulp.lpSum(s.values()) == 15, "squad_size"
    for pos, quota in SQUAD_QUOTA.items():
        prob += pulp.lpSum(s[p["id"]] for p in players
                           if p["position"] == pos) == quota, f"squad_{pos}"
    prob += pulp.lpSum(s[p["id"]] * p["cost"] for p in players) <= budget, "budget"
    for team in {p["team"] for p in players}:
        prob += pulp.lpSum(s[p["id"]] for p in players
                           if p["team"] == team) <= MAX_PER_TEAM, f"team_{team}"
    prob += pulp.lpSum(x.values()) == 11, "xi_size"
    for pos, (lo, hi) in FORMATION_BOUNDS.items():
        xi_pos = pulp.lpSum(x[p["id"]] for p in players if p["position"] == pos)
        prob += xi_pos >= lo, f"formation_{pos}_min"
        prob += xi_pos <= hi, f"formation_{pos}_max"
    prob += pulp.lpSum(c.values()) == 1, "one_captain"
    for p in players:
        prob += x[p["id"]] <= s[p["id"]], f"xi_in_squad_{p['id']}"
        prob += c[p["id"]] <= x[p["id"]], f"captain_in_xi_{p['id']}"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        raise RuntimeError(f"ILP not optimal: {status} (budget={budget}, "
                           f"max_price={max_price}, pool={len(players)})")
    squad = [p for p in players if s[p["id"]].value() > 0.5]
    xi_ids = {p["id"] for p in players if x[p["id"]].value() > 0.5}
    captain_id = next(p["id"] for p in players if c[p["id"]].value() > 0.5)
    return _finalise(squad, xi_ids, captain_id, budget, "ILP (PuLP/CBC)", status)


def _best_xi(squad: list[dict]) -> tuple[set[int], int]:
    """Best valid XI + captain from a fixed 15, by enumerating formations."""
    by_pos = {pos: sorted([p for p in squad if p["position"] == pos],
                          key=lambda p: -p["xpts_horizon"])
              for pos in SQUAD_QUOTA}
    best, best_val = None, -1.0
    for n_def in range(3, 6):
        for n_mid in range(2, 6):
            n_fwd = 10 - n_def - n_mid
            if not 1 <= n_fwd <= 3:
                continue
            xi = by_pos["GK"][:1] + by_pos["DEF"][:n_def] + \
                by_pos["MID"][:n_mid] + by_pos["FWD"][:n_fwd]
            captain = max(xi, key=lambda p: p["xpts_horizon"])
            xi_ids = {p["id"] for p in xi}
            bench = [p for p in squad if p["id"] not in xi_ids]
            val = (sum(p["xpts_horizon"] for p in xi) + captain["xpts_horizon"]
                   + BENCH_WEIGHT * sum(p["xpts_horizon"] for p in bench))
            if val > best_val:
                best, best_val = ({p["id"] for p in xi}, captain["id"]), val
    return best


def _objective(squad: list[dict]) -> float:
    xi_ids, captain_id = _best_xi(squad)
    xi = [p for p in squad if p["id"] in xi_ids]
    bench = [p for p in squad if p["id"] not in xi_ids]
    captain = next(p for p in squad if p["id"] == captain_id)
    return (sum(p["xpts_horizon"] for p in xi) + captain["xpts_horizon"]
            + BENCH_WEIGHT * sum(p["xpts_horizon"] for p in bench))


def solve_greedy(pool: list[dict], budget: float = 100.0) -> dict:
    """Greedy baseline: pick by xPts-per-million, respecting every rule,
    then repeatedly apply the single best same-position swap that improves
    the objective within budget (greedy local search) until none does.

    A pick is only taken if the remaining squad slots can still be filled
    within budget at the cheapest eligible prices for those positions
    (budget-feasibility lookahead), so the baseline is always a legal squad.
    XI/captain are chosen optimally for any given 15, which makes the
    ILP-vs-greedy gap purely a squad-selection gap. Even with the swap
    upgrades, greedy can strand itself in a local optimum the ILP avoids.
    """
    ranked = sorted(pool,
                    key=lambda p: -(p["xpts_horizon"] / max(p["cost"], 1e-9)))
    squad: list[dict] = []
    spent = 0.0

    def min_fill_cost(counts: dict) -> float:
        """Cost of a cheapest-first fill of the remaining slots.

        Must respect the max-3-per-club rule as well as position quotas:
        ignoring club caps lets greedy take an expensive player on the
        assumption of cheap fillers who turn out to be club-blocked, and
        then fail to complete a legal 15 even when one exists. The fill
        found is feasible but not provably cheapest, so this can only
        reject a pick conservatively, never accept an unfillable one.
        Returns inf when the remaining slots cannot be filled at all.
        """
        need = {pos: quota - counts[pos] for pos, quota in SQUAD_QUOTA.items()}
        if all(n == 0 for n in need.values()):
            return 0.0
        club_used: dict[str, int] = {}
        for p in squad:
            club_used[p["team"]] = club_used.get(p["team"], 0) + 1
        taken = {p["id"] for p in squad}
        total = 0.0
        for p in sorted((q for q in pool if q["id"] not in taken),
                        key=lambda q: q["cost"]):
            if need[p["position"]] <= 0:
                continue
            if club_used.get(p["team"], 0) >= MAX_PER_TEAM:
                continue
            need[p["position"]] -= 1
            club_used[p["team"]] = club_used.get(p["team"], 0) + 1
            total += p["cost"]
            if all(n == 0 for n in need.values()):
                return total
        return float("inf")

    for p in ranked:
        if len(squad) == 15:
            break
        counts = {pos: sum(1 for q in squad if q["position"] == pos)
                  for pos in SQUAD_QUOTA}
        if counts[p["position"]] >= SQUAD_QUOTA[p["position"]]:
            continue
        if sum(1 for q in squad if q["team"] == p["team"]) >= MAX_PER_TEAM:
            continue
        squad.append(p)
        counts[p["position"]] += 1
        if spent + p["cost"] + min_fill_cost(counts) > budget + 1e-9:
            squad.pop()
            continue
        spent += p["cost"]
    if len(squad) != 15:
        raise RuntimeError(f"Greedy failed to fill squad: {len(squad)}/15")

    # Greedy upgrade pass: best improving same-position swap, repeated.
    current = _objective(squad)
    while True:
        best_swap, best_val = None, current
        squad_ids = {p["id"] for p in squad}
        cost = sum(p["cost"] for p in squad)
        for out in squad:
            for inn in pool:
                if inn["id"] in squad_ids or inn["position"] != out["position"]:
                    continue
                if cost - out["cost"] + inn["cost"] > budget + 1e-9:
                    continue
                trial = [inn if p["id"] == out["id"] else p for p in squad]
                if sum(1 for p in trial if p["team"] == inn["team"]) > MAX_PER_TEAM:
                    continue
                val = _objective(trial)
                if val > best_val + 1e-9:
                    best_swap, best_val = trial, val
        if best_swap is None:
            break
        squad, current = best_swap, best_val

    xi_ids, captain_id = _best_xi(squad)
    return _finalise(squad, xi_ids, captain_id, budget,
                     "Greedy (xPts/GBP m + best-swap upgrades)", "Feasible")


def validate_solution(sol: dict, budget: float | None = None) -> list[str]:
    """Return a list of rule violations (empty = fully legal squad)."""
    budget = sol["budget"] if budget is None else budget
    squad, errors = sol["squad"], []
    if len(squad) != 15:
        errors.append(f"squad size {len(squad)} != 15")
    if len({p['id'] for p in squad}) != len(squad):
        errors.append("duplicate players in squad")
    for pos, quota in SQUAD_QUOTA.items():
        n = sum(1 for p in squad if p["position"] == pos)
        if n != quota:
            errors.append(f"{pos} count {n} != {quota}")
    cost = sum(p["cost"] for p in squad)
    if cost > budget + 1e-9:
        errors.append(f"cost {cost:.1f} > budget {budget:.1f}")
    for team in {p["team"] for p in squad}:
        n = sum(1 for p in squad if p["team"] == team)
        if n > MAX_PER_TEAM:
            errors.append(f"{n} players from {team} > {MAX_PER_TEAM}")
    for p in squad:
        if p.get("role") not in ("XI", "BENCH"):
            errors.append(f"{p.get('name', '?')} role {p.get('role')!r} "
                          "not XI/BENCH")
    xi = [p for p in squad if p.get("role") == "XI"]
    if len(xi) != 11:
        errors.append(f"XI size {len(xi)} != 11")
    for pos, (lo, hi) in FORMATION_BOUNDS.items():
        n = sum(1 for p in xi if p["position"] == pos)
        if not lo <= n <= hi:
            errors.append(f"formation {pos}={n} outside [{lo},{hi}]")
    captains = [p for p in squad if p.get("is_captain")]
    if len(captains) != 1:
        errors.append(f"{len(captains)} captains != 1")
    elif captains[0].get("role") != "XI":
        errors.append("captain not in XI")
    vices = [p for p in squad if p.get("is_vice_captain")]
    if len(vices) != 1:
        errors.append(f"{len(vices)} vice-captains != 1")
    elif vices[0].get("role") != "XI":
        errors.append("vice-captain not in XI")
    elif vices[0].get("is_captain"):
        errors.append("vice-captain is also captain")
    bench = [p for p in squad if p.get("role") == "BENCH"]
    # None-safe: a malformed bench_order is a violation to report, not a
    # TypeError from sorting None against ints.
    bench_orders = sorted((p.get("bench_order") for p in bench),
                          key=lambda v: (v is None, v))
    if bench_orders != [1, 2, 3, 4]:
        errors.append(f"bench order {bench_orders} != [1,2,3,4]")
    bench_gks = [p for p in bench if p["position"] == "GK"]
    if len(bench_gks) != 1 or bench_gks[0].get("bench_order") != 1:
        errors.append("reserve GK is not bench order 1")
    return errors
