"""Transparent expected-points (xPts) model.

For every player we estimate expected FPL points in each of the next
``HORIZON`` gameweeks (default 4, starting at the next GW):

    base_rate  = 0.50 * form + 0.30 * points_per_game + 0.20 * component_rate
    component_rate = 2.0                                   (60+ min appearance)
                   + xG/90 * goal_points[position]         (GK/DEF 6, MID 5, FWD 4)
                   + xA/90 * 3                             (assist)
                   + clean_sheets/90 * cs_points[position] (GK/DEF 4, MID 1, FWD 0)
                   + saves/90 / 3                          (GK save points)

    Small-sample shrinkage: base_rate is blended toward the positional median
    (players with >=450 minutes) with weight minutes / (minutes + 270), so a
    90-minute cameo cannot top the rankings on form alone.

    xPts(gw) = base_rate_shrunk
             * minutes_factor      0.5 + 0.5 * (minutes / max_minutes_in_league)
             * availability_factor chance_of_playing_next_round / 100 for the
                                   next GW (status fallback if null), recovering
                                   halfway to 1.0 in later GWs of the horizon
             * fixture_factor      1 + (3 - FDR) * 0.06, x1.02 home / x0.99 away
                                   (no fixture in a GW -> factor 0 for that GW)

Every input is a published field of the official FPL API; there are no
hidden coefficients beyond the ones above. ``xpts_horizon`` is the sum over
the horizon and is what the optimiser maximises (see optimiser.py).
"""
from __future__ import annotations

import math
import statistics

POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
GOAL_POINTS = {"GK": 6, "DEF": 6, "MID": 5, "FWD": 4}
CS_POINTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
HORIZON = 4
STATUS_AVAILABILITY = {"a": 1.0, "d": 0.75, "i": 0.0, "s": 0.0, "u": 0.0, "n": 0.0}


def _f(value, default=0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    # A NaN/inf input (e.g. form="nan") must not poison every xPts downstream.
    return out if math.isfinite(out) else default


def availability(player: dict) -> float:
    """Probability of playing the next GW, from chance_of_playing / status."""
    chance = player.get("chance_of_playing_next_round")
    if chance is not None:
        try:
            chance = float(chance)
        except (TypeError, ValueError):
            chance = None
        if chance is not None and math.isfinite(chance):
            return max(0.0, min(1.0, chance / 100.0))
    return STATUS_AVAILABILITY.get(player.get("status", "a"), 0.0)


def fixture_map(fixtures: list[dict], team_ids: list[int], gws: list[int]) -> dict:
    """{(team_id, gw): [(fdr, is_home, opponent_id), ...]} (list = DGW-safe)."""
    out: dict[tuple[int, int], list[tuple[int, bool, int]]] = {}
    for fx in fixtures:
        gw = fx.get("event")
        if gw not in gws:
            continue
        out.setdefault((fx["team_h"], gw), []).append(
            (fx["team_h_difficulty"], True, fx["team_a"]))
        out.setdefault((fx["team_a"], gw), []).append(
            (fx["team_a_difficulty"], False, fx["team_h"]))
    return out


def score_players(bootstrap: dict, fixtures: list[dict], next_gw: int,
                  horizon: int = HORIZON) -> list[dict]:
    """Return one scored dict per selectable player, best xPts first."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1 gameweek, got {horizon}")
    teams = {t["id"]: t for t in bootstrap["teams"]}
    gws = list(range(next_gw, next_gw + horizon))
    fx = fixture_map(fixtures, list(teams), gws)
    # Skip unknown element_types (e.g. a future non-player type) rather than
    # crashing the whole run on a KeyError.
    elements = [e for e in bootstrap["elements"]
                if e.get("can_select") and e.get("element_type") in POSITIONS]
    max_minutes = max((e["minutes"] for e in elements), default=1) or 1

    # First pass: unshrunk base rate, to get positional medians.
    raw = []
    for e in elements:
        pos = POSITIONS[e["element_type"]]
        component = (
            2.0
            + _f(e.get("expected_goals_per_90")) * GOAL_POINTS[pos]
            + _f(e.get("expected_assists_per_90")) * 3.0
            + _f(e.get("clean_sheets_per_90")) * CS_POINTS[pos]
            + (_f(e.get("saves_per_90")) / 3.0 if pos == "GK" else 0.0)
        )
        base = 0.50 * _f(e.get("form")) + 0.30 * _f(e.get("points_per_game")) + 0.20 * component
        raw.append((e, pos, component, base))

    medians = {}
    for pos in POSITIONS.values():
        vals = [b for e, p, _c, b in raw if p == pos and e["minutes"] >= 450]
        medians[pos] = statistics.median(vals) if vals else 2.0

    players = []
    for e, pos, component, base in raw:
        minutes = e["minutes"]
        shrink_w = minutes / (minutes + 270.0)
        base_shrunk = shrink_w * base + (1 - shrink_w) * medians[pos]
        reliability = min(1.0, minutes / max_minutes)
        minutes_factor = 0.5 + 0.5 * reliability
        avail = availability(e)

        per_gw, fixture_strs = {}, []
        for i, gw in enumerate(gws):
            avail_factor = avail if i == 0 else 0.5 + 0.5 * avail
            games = fx.get((e["team"], gw), [])
            gw_xpts = 0.0
            for fdr, is_home, opp in games:
                fixture_factor = (1 + (3 - fdr) * 0.06) * (1.02 if is_home else 0.99)
                gw_xpts += base_shrunk * minutes_factor * avail_factor * fixture_factor
                fixture_strs.append(
                    f"GW{gw} {'v' if is_home else '@'}{teams[opp]['short_name']} (FDR{fdr})")
            if not games:
                fixture_strs.append(f"GW{gw} BLANK")
            per_gw[gw] = round(gw_xpts, 3)

        players.append({
            "id": e["id"],
            "name": e["web_name"],
            "full_name": f"{e['first_name']} {e['second_name']}",
            "team_id": e["team"],
            "team": teams[e["team"]]["short_name"],
            "position": pos,
            "cost": e["now_cost"] / 10.0,
            "total_points": e["total_points"],
            "minutes": minutes,
            "form": _f(e.get("form")),
            "points_per_game": _f(e.get("points_per_game")),
            "xgi_per_90": _f(e.get("expected_goal_involvements_per_90")),
            "xg_per_90": _f(e.get("expected_goals_per_90")),
            "xa_per_90": _f(e.get("expected_assists_per_90")),
            "selected_by_percent": _f(e.get("selected_by_percent")),
            "status": e.get("status"),
            "chance_of_playing_next_round": e.get("chance_of_playing_next_round"),
            "availability": avail,
            "minutes_reliability": round(reliability, 3),
            "base_rate": round(base, 3),
            "base_rate_shrunk": round(base_shrunk, 3),
            "component_rate": round(component, 3),
            "fixtures": "; ".join(fixture_strs),
            "xpts_by_gw": per_gw,
            "xpts_next_gw": per_gw[gws[0]],
            "xpts_horizon": round(sum(per_gw.values()), 3),
        })
    players.sort(key=lambda p: -p["xpts_horizon"])
    return players


def eligible_pool(players: list[dict], min_minutes: int = 90) -> list[dict]:
    """Pool the optimiser may pick from.

    Excludes players who have left / are unavailable (status u/n), suspended
    or injured with 0% chance of playing next GW (i/s with availability 0),
    and near-zero-minute players whose rates are pure shrinkage noise.
    Doubtful players (status d, availability > 0) stay in, discounted.
    """
    return [p for p in players
            if p["status"] in ("a", "d") and p["availability"] > 0
            and p["minutes"] >= min_minutes]
