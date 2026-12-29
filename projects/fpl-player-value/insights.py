#!/usr/bin/env python3
"""Proactive, pure-logic insights for the FPL Player Value project.

No I/O and no third-party dependencies: every function takes plain player
dicts (the shape produced by ``build_players`` / ``players_clean.csv``) and
returns plain dicts/lists, so the same rules can be unit-tested here and
mirrored in the dashboard's JavaScript.

What it provides
----------------
* ``player_alerts`` / ``alerts_engine`` - form surges and slumps, value,
  low-ownership differentials, underlying xGI, injury/status flags and
  (when fixture data is present) fixture-difficulty swings.
* ``buy_score`` / ``transfer_suggestions`` - ranked transfer targets, or
  concrete same-position swaps out of a manager's current squad, each with
  human-readable reasoning.
* ``filter_players`` - search / position / price / ownership / form / status
  filtering plus sorting (the dashboard controls mirror this).
* ``toggle_watchlist`` / ``prune_watchlist`` - watchlist state transitions
  (the dashboard persists the same list in ``localStorage``).

Fixture difficulty is used *only if the data allows*: a player may carry
``avg_fdr_next5`` / ``fdr_next`` numbers, or a ``fixtures`` string in the
sibling optimiser project's format (``"GW18 vTOT (FDR3); GW19 @CHE (FDR4)"``,
``"GW20 BLANK"``).  The bootstrap-static snapshot behind this project has
neither, so fixture alerts simply do not fire on that data - they are never
invented.
"""
from __future__ import annotations

import math
import re

MIN_MINUTES = 450
DIFFERENTIAL_MAX_OWNERSHIP = 10.0
UNAVAILABLE_STATUSES = {"i", "s", "u", "n"}   # injured/suspended/unavailable/not-in-squad
STATUS_LABELS = {
    "a": "available", "d": "doubtful", "i": "injured", "s": "suspended",
    "u": "unavailable (left club / not selectable)", "n": "not in squad",
}
_FDR_RE = re.compile(r"FDR\s*([1-5])", re.IGNORECASE)
SORT_KEYS = ("points_per_million", "form_per_million", "form", "xgi_per_90",
             "total_points", "points_per_90", "price_m", "ownership_pct",
             "minutes", "buy_score")


def _f(player: dict, key: str, default: float = 0.0) -> float:
    try:
        value = float(player.get(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def parse_fixture_difficulty(player: dict) -> dict | None:
    """Average FDR + blank count from whatever fixture data exists, else None."""
    for key in ("avg_fdr_next5", "avg_fdr", "fdr_next", "next_fdr"):
        if player.get(key) not in (None, ""):
            avg = _f(player, key, default=float("nan"))
            if math.isfinite(avg) and 1.0 <= avg <= 5.0:
                return {"avg_fdr": round(avg, 2), "fixtures": 1, "blanks": 0}
    fixtures = player.get("fixtures")
    if isinstance(fixtures, str) and fixtures.strip():
        fdrs = [int(m) for m in _FDR_RE.findall(fixtures)]
        blanks = len(re.findall(r"\bBLANK\b", fixtures, re.IGNORECASE))
        if fdrs or blanks:
            return {"avg_fdr": round(sum(fdrs) / len(fdrs), 2) if fdrs else None,
                    "fixtures": len(fdrs), "blanks": blanks}
    return None


def buy_score(player: dict) -> float:
    """Transparent 0-100-ish transfer-target score (higher is better).

    Components (all capped so one extreme cannot dominate):
      form/£m (x25, cap 35) + pts/£m (x1.2, cap 24) + xGI/90 for attackers
      (x30, cap 25; defenders/GK get clean-sheet-flavoured credit via
      pts/90 instead) + form (x1.5, cap 12) + differential bonus when
      ownership <10% (up to 6) + easy-fixture bonus / hard-fixture penalty
      when fixture data exists.  Unavailable players score 0; doubtful
      players are halved.  Small samples (<450 mins) are discounted.
    """
    status = str(player.get("status", "a") or "a").lower()
    if status in UNAVAILABLE_STATUSES:
        return 0.0
    score = (min(_f(player, "form_per_million") * 25.0, 35.0)
             + min(_f(player, "points_per_million") * 1.2, 24.0)
             + min(_f(player, "form") * 1.5, 12.0))
    if player.get("position") in ("MID", "FWD"):
        score += min(_f(player, "xgi_per_90") * 30.0, 25.0)
    else:
        score += min(_f(player, "points_per_90") * 3.0, 18.0)
    ownership = _f(player, "ownership_pct", 100.0)
    if ownership < DIFFERENTIAL_MAX_OWNERSHIP:
        score += 6.0 * (1.0 - ownership / DIFFERENTIAL_MAX_OWNERSHIP)
    fixture = parse_fixture_difficulty(player)
    if fixture and fixture["avg_fdr"] is not None:
        score += (3.0 - fixture["avg_fdr"]) * 4.0   # FDR2 avg -> +4, FDR4 -> -4
        score -= 6.0 * fixture["blanks"]
    minutes = _f(player, "minutes")
    if minutes < MIN_MINUTES:
        score *= 0.55 + 0.45 * (minutes / MIN_MINUTES) if minutes > 0 else 0.55
    if status == "d":
        score *= 0.5
    return round(max(score, 0.0), 2)


def _alert(player, kind, severity, score, headline, reason, action):
    return {"player_id": player.get("player_id", player.get("id")),
            "name": player.get("name"), "team": player.get("team"),
            "position": player.get("position"), "price_m": _f(player, "price_m"),
            "kind": kind, "severity": severity, "score": round(float(score), 2),
            "headline": headline, "reason": reason, "action": action}


def player_alerts(player: dict, min_minutes: int = MIN_MINUTES) -> list[dict]:
    """All alerts that fire for one player (possibly empty)."""
    alerts: list[dict] = []
    status = str(player.get("status", "a") or "a").lower()
    news = str(player.get("news") or "").strip()
    form, minutes = _f(player, "form"), _f(player, "minutes")
    ownership = _f(player, "ownership_pct", 100.0)
    xgi90 = _f(player, "xgi_per_90")
    attacker = player.get("position") in ("MID", "FWD")

    if status in UNAVAILABLE_STATUSES or status == "d":
        severity = "high" if status in UNAVAILABLE_STATUSES else "medium"
        # Score scales with ownership: an injured 40%-owned regular matters
        # to far more managers than an injured 0.1%-owned fringe player.
        alerts.append(_alert(
            player, "status", severity,
            (60 + min(ownership, 25.0)) if severity == "high"
            else (45 + min(ownership, 20.0)),
            f"{player.get('name')} is {STATUS_LABELS.get(status, status)}",
            news or f"FPL status flag '{status}' ({STATUS_LABELS.get(status, status)}).",
            "Avoid / plan a transfer out" if severity == "high"
            else "Check team news before the deadline; have bench cover ready"))
    if status in UNAVAILABLE_STATUSES:
        return alerts  # never pitch an unavailable player as a buy/differential
    if minutes < min_minutes:
        return alerts  # rate stats below are not trustworthy on tiny samples

    if form >= 6.0:
        alerts.append(_alert(
            player, "form_surge", "medium", 50 + form * 4,
            f"{player.get('name')} is in form ({form:.1f})",
            f"Form {form:.1f} at £{_f(player, 'price_m'):.1f}m "
            f"({_f(player, 'form_per_million'):.2f} form/£m).",
            "Strong transfer-in candidate while the run lasts"))
    elif form <= 2.0 and _f(player, "total_points") >= 40:
        alerts.append(_alert(
            player, "form_slump", "low", 45 - form * 5,
            f"{player.get('name')} has gone cold (form {form:.1f})",
            f"Only {form:.1f} form despite {_f(player, 'total_points'):.0f} "
            "season points - past returns, not current ones.",
            "Consider selling before value/points stall further"))
    if _f(player, "points_per_million") >= 15.0:
        alerts.append(_alert(
            player, "value", "medium", 40 + _f(player, "points_per_million"),
            f"{player.get('name')} is elite value "
            f"({_f(player, 'points_per_million'):.1f} pts/£m)",
            f"{_f(player, 'total_points'):.0f} points for "
            f"£{_f(player, 'price_m'):.1f}m.",
            "Budget enabler: frees funds for premiums elsewhere"))
    if attacker and ownership < DIFFERENTIAL_MAX_OWNERSHIP and xgi90 >= 0.45:
        alerts.append(_alert(
            player, "differential", "medium", 45 + xgi90 * 40,
            f"Differential: {player.get('name')} ({ownership:.1f}% owned)",
            f"{xgi90:.2f} xGI/90 at only {ownership:.1f}% ownership - "
            "returns the crowd mostly misses.",
            "Rank-climbing pick if minutes look secure"))
    if attacker and xgi90 >= 0.65:
        alerts.append(_alert(
            player, "underlying", "low", 35 + xgi90 * 40,
            f"{player.get('name')} has elite underlying numbers",
            f"{xgi90:.2f} xGI/90 over {minutes:.0f} minutes - chance "
            "involvement supports sustainable returns.",
            "Hold / buy: process is stronger than a hot streak"))
    fixture = parse_fixture_difficulty(player)
    if fixture:
        if fixture["blanks"]:
            alerts.append(_alert(
                player, "fixture_blank", "high", 80,
                f"{player.get('name')} has {fixture['blanks']} blank gameweek(s)",
                "No fixture in part of the upcoming run (scores 0 that week).",
                "Bench, transfer out, or plan a chip around the blank"))
        elif fixture["avg_fdr"] is not None and fixture["avg_fdr"] <= 2.4:
            alerts.append(_alert(
                player, "fixture_easy", "medium", 55 + (3 - fixture["avg_fdr"]) * 15,
                f"Kind fixtures for {player.get('name')} (avg FDR {fixture['avg_fdr']:.1f})",
                "Upcoming opponents are rated among the easiest (FPL FDR).",
                "Good window to buy / captain"))
        elif fixture["avg_fdr"] is not None and fixture["avg_fdr"] >= 3.8:
            alerts.append(_alert(
                player, "fixture_hard", "medium", 50 + (fixture["avg_fdr"] - 3) * 15,
                f"Tough fixtures for {player.get('name')} (avg FDR {fixture['avg_fdr']:.1f})",
                "Upcoming opponents are rated among the hardest (FPL FDR).",
                "Delay buying / consider selling before the run"))
    return alerts


_SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}


def alerts_engine(players: list[dict], limit: int = 20,
                  min_minutes: int = MIN_MINUTES,
                  kinds: set[str] | None = None) -> list[dict]:
    """Ranked, de-duplicated alert feed across a player pool.

    Only ``min_minutes`` players enter the feed: without that, hundreds of
    fringe/unavailable players' status flags would drown every useful
    alert.  (``player_alerts`` still reports status for any single player,
    e.g. one on a watchlist.)  Ranking is by score, which already encodes
    severity and ownership relevance.
    """
    feed: list[dict] = []
    for player in players:
        if _f(player, "minutes") < min_minutes:
            continue
        for alert in player_alerts(player, min_minutes=min_minutes):
            if kinds is None or alert["kind"] in kinds:
                feed.append(alert)
    feed.sort(key=lambda a: (-a["score"],
                             -_SEVERITY_RANK.get(a["severity"], 0),
                             str(a["name"])))
    seen, out = set(), []
    for alert in feed:
        key = (alert["player_id"], alert["kind"])
        if key in seen:
            continue
        seen.add(key)
        out.append(alert)
        if len(out) >= max(limit, 0):
            break
    return out


def _reasons(player: dict) -> list[str]:
    reasons = [f"buy score {buy_score(player):.1f}",
               f"form {_f(player, 'form'):.1f} "
               f"({_f(player, 'form_per_million'):.2f}/£m)",
               f"{_f(player, 'points_per_million'):.1f} pts/£m"]
    if player.get("position") in ("MID", "FWD"):
        reasons.append(f"{_f(player, 'xgi_per_90'):.2f} xGI/90")
    ownership = _f(player, "ownership_pct", 100.0)
    if ownership < DIFFERENTIAL_MAX_OWNERSHIP:
        reasons.append(f"differential at {ownership:.1f}% ownership")
    fixture = parse_fixture_difficulty(player)
    if fixture and fixture["avg_fdr"] is not None:
        reasons.append(f"avg FDR {fixture['avg_fdr']:.1f} upcoming")
    if str(player.get("status", "a")).lower() == "d":
        reasons.append("CAUTION: doubtful - check team news")
    return reasons


def transfer_suggestions(players: list[dict], owned_ids=None, bank_m: float = 0.0,
                         limit: int = 8, min_minutes: int = MIN_MINUTES) -> list[dict]:
    """Transfer advice with reasoning.

    With ``owned_ids``: concrete same-position swaps (weakest owned players
    out, best affordable replacements in; a swap must improve buy score and
    respect ``bank_m``).  Without: the best available buy targets overall.
    Unavailable players are never suggested as buys.
    """
    pool = [p for p in players
            if _f(p, "minutes") >= min_minutes
            and str(p.get("status", "a") or "a").lower() not in UNAVAILABLE_STATUSES]
    if not owned_ids:
        ranked = sorted(pool, key=lambda p: -buy_score(p))[:max(limit, 0)]
        return [{"action": "buy", "in": _summary(p), "out": None,
                 "price_delta_m": _f(p, "price_m"), "score_gain": buy_score(p),
                 "reasons": _reasons(p)} for p in ranked]

    owned = [p for p in players
             if p.get("player_id", p.get("id")) in set(owned_ids)]
    owned_ids_set = {p.get("player_id", p.get("id")) for p in owned}
    suggestions = []
    for out in sorted(owned, key=buy_score):          # weakest first
        budget = _f(out, "price_m") + max(bank_m, 0.0)
        candidates = [p for p in pool
                      if p.get("position") == out.get("position")
                      and p.get("player_id", p.get("id")) not in owned_ids_set
                      and _f(p, "price_m") <= budget + 1e-9
                      and buy_score(p) > buy_score(out)]
        if not candidates:
            continue
        best = max(candidates, key=buy_score)
        suggestions.append({
            "action": "swap", "in": _summary(best), "out": _summary(out),
            "price_delta_m": round(_f(best, "price_m") - _f(out, "price_m"), 1),
            "score_gain": round(buy_score(best) - buy_score(out), 2),
            "reasons": _reasons(best) + [
                f"replaces {out.get('name')} (buy score {buy_score(out):.1f}, "
                f"form {_f(out, 'form'):.1f})"]})
    suggestions.sort(key=lambda s: -s["score_gain"])
    return suggestions[:max(limit, 0)]


def _summary(player: dict) -> dict:
    return {"player_id": player.get("player_id", player.get("id")),
            "name": player.get("name"), "team": player.get("team"),
            "position": player.get("position"),
            "price_m": _f(player, "price_m"), "form": _f(player, "form"),
            "ownership_pct": _f(player, "ownership_pct"),
            "buy_score": buy_score(player)}


def filter_players(players: list[dict], query: str = "", position: str = "ALL",
                   max_price_m: float | None = None,
                   max_ownership_pct: float | None = None,
                   min_form: float | None = None, available_only: bool = False,
                   watchlist_ids=None, watchlist_only: bool = False,
                   sort_by: str = "buy_score", descending: bool = True,
                   limit: int | None = None) -> list[dict]:
    """Search/filter/sort exactly as the dashboard controls do."""
    if sort_by not in SORT_KEYS:
        raise ValueError(f"sort_by must be one of {SORT_KEYS}, got {sort_by!r}")
    q = (query or "").strip().lower()
    watch = set(watchlist_ids or [])
    out = []
    for p in players:
        if position not in (None, "", "ALL") and p.get("position") != position:
            continue
        if q and q not in f"{p.get('name', '')} {p.get('full_name', '')} " \
                          f"{p.get('team', '')}".lower():
            continue
        if max_price_m is not None and _f(p, "price_m") > max_price_m + 1e-9:
            continue
        if (max_ownership_pct is not None
                and _f(p, "ownership_pct") > max_ownership_pct + 1e-9):
            continue
        if min_form is not None and _f(p, "form") < min_form - 1e-9:
            continue
        if available_only and str(p.get("status", "a") or "a").lower() \
                in UNAVAILABLE_STATUSES | {"d"}:
            continue
        if watchlist_only and p.get("player_id", p.get("id")) not in watch:
            continue
        out.append(p)
    key = buy_score if sort_by == "buy_score" else (lambda p: _f(p, sort_by))
    out.sort(key=lambda p: (key(p), str(p.get("name"))), reverse=descending)
    return out[:limit] if limit is not None else out


def toggle_watchlist(watchlist_ids, player_id) -> list:
    """Return a new watchlist with ``player_id`` added/removed (order kept)."""
    watch = list(dict.fromkeys(watchlist_ids or []))
    if player_id in watch:
        watch.remove(player_id)
    elif player_id is not None:
        watch.append(player_id)
    return watch


def prune_watchlist(watchlist_ids, players: list[dict]) -> list:
    """Drop watchlist ids that no longer exist in the player pool."""
    known = {p.get("player_id", p.get("id")) for p in players}
    return [i for i in dict.fromkeys(watchlist_ids or []) if i in known]
