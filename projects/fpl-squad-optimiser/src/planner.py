"""Planning logic on top of a solved squad: captaincy, chips, scenarios.

Pure functions over plain dicts (the shapes produced by ``model.score_players``
and ``optimiser.solve_ilp``), so they are unit-testable without the solver
and the dashboard can mirror the same rules in JavaScript.

* ``captain_ranking``  - who to captain (next GW or horizon) and why, with
  the vice-captain as the best remaining XI player.
* ``chip_planner``     - wildcard / free-hit / bench-boost / triple-captain
  advice from squad state: how many players are unavailable or blanking,
  bench strength, captain ceiling, free transfers and bank.  Every verdict
  carries its reasons; thresholds are stated, not hidden.
* ``validate_user_squad`` - budget / team / formation / quota / lock / ban
  validation for a hand-picked squad, returning human-readable violations.
* ``compare_scenarios`` - side-by-side deltas of solved scenarios vs a base.
"""
from __future__ import annotations

import math

from .optimiser import (FORMATION_BOUNDS, MAX_PER_TEAM, SQUAD_QUOTA,
                        parse_formation, validate_solution)

CHIPS = ("wildcard", "free_hit", "bench_boost", "triple_captain")


def _f(player: dict, key: str, default: float = 0.0) -> float:
    try:
        value = float(player.get(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _xi(squad: list[dict]) -> list[dict]:
    xi = [p for p in squad if p.get("role") == "XI"]
    return xi or list(squad)   # a bare player list is treated as candidates


def captain_ranking(squad: list[dict], metric: str = "xpts_next_gw",
                    limit: int = 5) -> list[dict]:
    """Ranked captain options from the XI (or a candidate pool).

    Score = metric xPts, discounted by availability (a doubtful captain is
    a coin flip) with a small form tie-break.  Reasoning strings state the
    numbers behind each pick; rank 2 is the natural vice-captain.
    """
    if metric not in ("xpts_next_gw", "xpts_horizon"):
        raise ValueError(f"metric must be xpts_next_gw/xpts_horizon, got {metric!r}")
    ranked = []
    for p in _xi(squad):
        availability = _f(p, "availability", 1.0)
        score = _f(p, metric) * (0.35 + 0.65 * availability) \
            + min(_f(p, "form"), 10.0) * 0.05
        reasons = [f"{_f(p, metric):.2f} {metric.replace('_', ' ')}",
                   f"form {_f(p, 'form'):.1f}"]
        if availability < 1.0:
            reasons.append(f"availability only {availability:.0%} - risky armband")
        if p.get("fixtures"):
            reasons.append(f"fixtures: {str(p['fixtures']).split(';')[0].strip()}")
        ranked.append({"id": p.get("id"), "name": p.get("name"),
                       "team": p.get("team"), "position": p.get("position"),
                       "score": round(score, 3), "reasons": reasons})
    ranked.sort(key=lambda r: (-r["score"], str(r["name"])))
    for i, row in enumerate(ranked):
        row["role_suggestion"] = ("captain" if i == 0 else
                                  "vice_captain" if i == 1 else "alternative")
    return ranked[:max(limit, 0)]


def _blanking(player: dict) -> bool:
    fixtures = str(player.get("fixtures") or "")
    return "BLANK" in fixtures.split(";")[0].upper() if fixtures else False


def chip_planner(squad: list[dict], free_transfers: int = 1, bank_m: float = 0.0,
                 chips_available=CHIPS, optimal_objective: float | None = None,
                 current_objective: float | None = None) -> list[dict]:
    """Advice for each chip: verdict, 0-100 score and explicit reasons.

    Rules of thumb (transparent, deliberately simple):
    * Wildcard - value grows with unavailable/doubtful/blanking XI players
      and with the xPts gap to the optimal squad; pointless if 2 free
      transfers already fix the problems.
    * Free Hit - for one bad week: several XI blanks/unavailable that a
      wildcard would over-fix (squad otherwise healthy).
    * Bench Boost - bench xPts next GW: >=16 strong, >=12 playable, else hold.
    * Triple Captain - captain next-GW xPts: >=8 strong, >=6.5 playable.
    Chips not in ``chips_available`` are reported as unavailable, score 0.
    """
    xi, bench = _xi(squad), [p for p in squad if p.get("role") == "BENCH"]
    unavailable = [p for p in xi if _f(p, "availability", 1.0) <= 0.25]
    doubtful = [p for p in xi if 0.25 < _f(p, "availability", 1.0) < 1.0]
    blanking = [p for p in xi if _blanking(p)]
    problems = len(unavailable) + len(blanking)
    bench_xpts = sum(_f(p, "xpts_next_gw") for p in bench)
    captains = captain_ranking(squad, "xpts_next_gw", limit=1)
    captain_xpts = _f(next((p for p in xi
                            if captains and p.get("name") == captains[0]["name"]),
                           {}), "xpts_next_gw")
    gap = (optimal_objective - current_objective
           if optimal_objective is not None and current_objective is not None
           else None)
    available = set(chips_available or ())
    advice = []

    def add(chip, score, reasons):
        if chip not in available:
            advice.append({"chip": chip, "verdict": "unavailable", "score": 0,
                           "reasons": ["chip already used / not available"]})
            return
        score = max(0, min(100, round(score)))
        verdict = ("play" if score >= 65 else
                   "consider" if score >= 40 else "hold")
        advice.append({"chip": chip, "verdict": verdict, "score": score,
                       "reasons": reasons})

    wc_reasons = [f"{problems} XI player(s) unavailable/blanking, "
                  f"{len(doubtful)} doubtful",
                  f"{free_transfers} free transfer(s), £{bank_m:.1f}m bank"]
    wc_score = problems * 18 + len(doubtful) * 6 - max(free_transfers - 1, 0) * 10
    if gap is not None:
        wc_reasons.append(f"{gap:.1f} objective xPts behind the optimal squad")
        wc_score += min(max(gap, 0.0), 30.0)
    if problems <= free_transfers and (gap is None or gap < 8):
        wc_reasons.append("free transfers can fix this - save the wildcard")
        wc_score = min(wc_score, 30)
    add("wildcard", wc_score, wc_reasons)

    fh_reasons = [f"{len(blanking)} XI blank(s), {len(unavailable)} unavailable "
                  "this week"]
    fh_score = len(blanking) * 22 + len(unavailable) * 14
    if problems >= 4 and len(doubtful) == 0:
        fh_reasons.append("one bad week in an otherwise healthy squad suits "
                          "a free hit over a wildcard")
    elif problems <= 1:
        fh_reasons.append("squad is fine this week - a free hit would be wasted")
    add("free_hit", fh_score, fh_reasons)

    bb_reasons = [f"bench projects {bench_xpts:.1f} xPts next GW "
                  f"({len(bench)} players)"]
    if bench_xpts >= 16:
        bb_reasons.append("strong bench - bench boost territory (>=16)")
    elif bench_xpts >= 12:
        bb_reasons.append("playable bench (>=12) if no better week is coming")
    else:
        bb_reasons.append("weak bench - hold until it projects >=12, ideally 16+")
    # Calibrated: 12 xPts -> 50 (consider), 16 -> 75 (play).
    add("bench_boost", bench_xpts * 6.25 - 25, bb_reasons)

    tc_reasons = [f"best captain projects {captain_xpts:.1f} xPts next GW"
                  + (f" ({captains[0]['name']})" if captains else "")]
    if captain_xpts >= 8:
        tc_reasons.append("elite captain ceiling (>=8) - triple captain territory")
    elif captain_xpts >= 6.5:
        tc_reasons.append("good captain week (>=6.5); a double gameweek would "
                          "usually be better")
    else:
        tc_reasons.append("ordinary captain week - hold for >=6.5, ideally 8+ "
                          "or a double gameweek")
    # Calibrated: 6.5 xPts -> ~51 (consider), 8 -> ~77 (play).
    add("triple_captain", (captain_xpts - 3.5) * 17, tc_reasons)
    return advice


def validate_user_squad(squad: list[dict], budget: float = 100.0,
                        lock_ids=None, ban_ids=None,
                        captain_id: int | None = None,
                        formation: str | None = None) -> list[str]:
    """Human-readable violations for a hand-picked squad (empty = legal).

    Wraps the optimiser's structural validator (quotas, formation bounds,
    captain/vice/bench order) and adds the planner-level checks a user
    editing a squad actually hits: budget headroom, lock/ban compliance,
    forced captain/formation mismatch and duplicate picks.  Partial squads
    (<15, e.g. mid-edit in the dashboard) get quota/budget/team checks only,
    not XI/bench structural errors.
    """
    errors: list[str] = []
    ids = [p.get("id") for p in squad]
    if len(set(ids)) != len(ids):
        errors.append("duplicate players in squad")
    cost = sum(_f(p, "cost") for p in squad)
    if cost > budget + 1e-9:
        errors.append(f"cost £{cost:.1f}m exceeds budget £{budget:.1f}m "
                      f"by £{cost - budget:.1f}m")
    for pos, quota in SQUAD_QUOTA.items():
        n = sum(1 for p in squad if p.get("position") == pos)
        if n > quota:
            errors.append(f"{n} {pos} exceeds squad quota {quota}")
        elif len(squad) == 15 and n != quota:
            errors.append(f"{pos} count {n} != {quota}")
    for team in sorted({p.get("team") for p in squad if p.get("team")}):
        n = sum(1 for p in squad if p.get("team") == team)
        if n > MAX_PER_TEAM:
            errors.append(f"{n} players from {team} > {MAX_PER_TEAM} per club")
    id_set = set(ids)
    for pid in sorted(set(lock_ids or ()) - id_set):
        errors.append(f"locked player id {pid} is not in the squad")
    for pid in sorted(set(ban_ids or ()) & id_set):
        errors.append(f"banned player id {pid} is in the squad")
    if captain_id is not None:
        captain = next((p for p in squad if p.get("id") == captain_id), None)
        if captain is None:
            errors.append(f"captain id {captain_id} is not in the squad")
        elif squad and captain.get("role") not in (None, "XI"):
            errors.append("captain must be in the starting XI")
    if formation is not None:
        counts = parse_formation(formation)   # raises ValueError if illegal
        xi = [p for p in squad if p.get("role") == "XI"]
        if len(xi) == 11:
            for pos in ("DEF", "MID", "FWD"):
                n = sum(1 for p in xi if p.get("position") == pos)
                if n != counts[pos]:
                    errors.append(f"XI has {n} {pos}, formation {formation} "
                                  f"needs {counts[pos]}")
    if len(squad) == 15 and all(p.get("role") in ("XI", "BENCH") for p in squad):
        structural = validate_solution({"budget": budget, "squad": squad}, budget)
        for error in structural:      # budget/quota/team already reported above
            if not any(k in error for k in ("budget", "count", "players from")):
                errors.append(error)
    return errors


def compare_scenarios(scenarios: list[dict], base_label: str | None = None) -> dict:
    """Delta table of solved scenarios against a base (default: first/Base*).

    Each scenario needs label/cost/objective_xpts (the shape ``main`` writes
    to metrics.json).  Returns rows with deltas and xPts-per-£m efficiency,
    plus the best-objective label.  Empty input is a valid, empty comparison.
    """
    if not scenarios:
        return {"base": None, "best": None, "rows": []}
    base = next((s for s in scenarios if s.get("label") == base_label), None) \
        or next((s for s in scenarios
                 if str(s.get("label", "")).startswith("Base")), scenarios[0])
    rows = []
    for s in scenarios:
        delta = _f(s, "objective_xpts") - _f(base, "objective_xpts")
        cost_delta = _f(s, "cost") - _f(base, "cost")
        rows.append({
            "label": s.get("label"), "cost": _f(s, "cost"),
            "formation": s.get("formation"), "captain": s.get("captain"),
            "objective_xpts": _f(s, "objective_xpts"),
            "delta_vs_base": round(delta, 2),
            "cost_delta_vs_base": round(cost_delta, 1),
            "xpts_per_extra_million": (round(delta / cost_delta, 2)
                                       if abs(cost_delta) > 1e-9 else None),
            "is_base": s is base})
    best = max(rows, key=lambda r: r["objective_xpts"])
    return {"base": base.get("label"), "best": best["label"], "rows": rows}
