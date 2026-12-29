"""Pure shot-filter / finishing / insight logic for the xG model.

Operates on plain row dicts (or anything dict-like) so it can be unit
tested without pandas and mirrored exactly by the dashboard JavaScript.
A row needs: ``oof_xg`` (or ``xg``), ``is_goal``, ``player``, ``team``,
``body_part``, ``shot_type`` and ``play_pattern``; missing optional
fields are treated as unknown rather than crashing a filter.
"""
from __future__ import annotations

# Chance-quality tiers on model xG. Boundaries chosen so tiers read the
# way analysts talk: a 0.35+ shot is a genuinely big chance, <0.03 is a
# speculative effort. Penalties (~0.76) land in "big chance" by design.
TIERS = [
    ("big chance", 0.35),
    ("good chance", 0.15),
    ("half chance", 0.07),
    ("low-quality", 0.03),
    ("speculative", 0.0),
]
XG_BANDS = {  # label -> (min inclusive, max exclusive)
    "all": (0.0, 1.01),
    "speculative (<0.03)": (0.0, 0.03),
    "low (0.03-0.07)": (0.03, 0.07),
    "half (0.07-0.15)": (0.07, 0.15),
    "good (0.15-0.35)": (0.15, 0.35),
    "big (0.35+)": (0.35, 1.01),
}
SITUATIONS = {  # friendly label -> (field, accepted values)
    "all": (None, None),
    "open play": ("shot_type", {"Open Play"}),
    "penalty": ("shot_type", {"Penalty"}),
    "free kick": ("shot_type", {"Free Kick"}),
    "from corner": ("play_pattern", {"From Corner"}),
    "counter-attack": ("play_pattern", {"From Counter"}),
    "from throw-in": ("play_pattern", {"From Throw In"}),
}


def _xg(row) -> float:
    for key in ("oof_xg", "pred_xg", "xg"):
        if row.get(key) is not None:
            return float(row[key])
    raise ValueError("shot row has no xG value (oof_xg/pred_xg/xg)")


def chance_tier(xg: float) -> str:
    xg = float(xg)
    if not 0.0 <= xg <= 1.0:
        raise ValueError(f"xG must be in [0, 1], got {xg}")
    for label, floor in TIERS:
        if xg >= floor:
            return label
    return "speculative"  # pragma: no cover - floor 0.0 always matches


def filter_shots(rows, body_part: str = "all", situation: str = "all",
                 xg_band: str = "all", outcome: str = "all",
                 team: str = "all") -> list:
    """Filter shot rows; every dimension defaults to 'all' (no-op).

    Unknown filter values raise ValueError listing the valid options, so
    a typo in the dashboard/CLI fails loudly instead of showing 0 shots.
    """
    if situation not in SITUATIONS:
        raise ValueError(f"unknown situation {situation!r}; "
                         f"expected one of {sorted(SITUATIONS)}")
    if xg_band not in XG_BANDS:
        raise ValueError(f"unknown xG band {xg_band!r}; "
                         f"expected one of {sorted(XG_BANDS)}")
    if outcome not in ("all", "goals", "non-goals"):
        raise ValueError("outcome must be all / goals / non-goals")
    field, values = SITUATIONS[situation]
    lo, hi = XG_BANDS[xg_band]
    out = []
    for row in rows:
        if body_part != "all" and row.get("body_part") != body_part:
            continue
        if field and row.get(field) not in values:
            continue
        if team != "all" and row.get("team") != team:
            continue
        if outcome == "goals" and not int(row.get("is_goal", 0)):
            continue
        if outcome == "non-goals" and int(row.get("is_goal", 0)):
            continue
        if not lo <= _xg(row) < hi:
            continue
        out.append(row)
    return out


def summarise(rows) -> dict:
    """Headline numbers for a (filtered) shot set, empty-safe."""
    rows = list(rows)
    shots = len(rows)
    goals = sum(int(r.get("is_goal", 0)) for r in rows)
    xg = sum(_xg(r) for r in rows)
    return {
        "shots": shots,
        "goals": goals,
        "xg": round(xg, 2),
        "goals_minus_xg": round(goals - xg, 2),
        "xg_per_shot": round(xg / shots, 4) if shots else None,
        "conversion": round(goals / shots, 4) if shots else None,
        "big_chances": sum(1 for r in rows if _xg(r) >= 0.35),
    }


def tier_breakdown(rows) -> list[dict]:
    """Shot/goal/xG counts per chance-quality tier, best tier first."""
    rows = list(rows)
    out = []
    for label, _floor in TIERS:
        subset = [r for r in rows if chance_tier(_xg(r)) == label]
        s = summarise(subset)
        out.append({"tier": label, **s,
                    "share_of_shots": (round(len(subset) / len(rows), 4)
                                       if rows else None)})
    return out


def finishing_table(rows, group: str = "player", min_shots: int = 20,
                    top: int | None = None) -> list[dict]:
    """Goals-minus-xG overperformance by player (or team).

    ``min_shots`` guards the classic trap: 2 goals from 0.4 xG in 3 shots
    is noise, not finishing skill. Sorted most over-performing first;
    each row also carries xG/shot so chance quality is visible beside
    the finishing delta.
    """
    if group not in ("player", "team"):
        raise ValueError("group must be 'player' or 'team'")
    if min_shots < 1:
        raise ValueError("min_shots must be >= 1")
    buckets: dict[str, list] = {}
    for row in rows:
        name = row.get(group)
        if name:
            buckets.setdefault(str(name), []).append(row)
    table = []
    for name, subset in buckets.items():
        if len(subset) < min_shots:
            continue
        s = summarise(subset)
        table.append({group: name,
                      "team": subset[0].get("team") if group == "player"
                      else name,
                      **s})
    table.sort(key=lambda r: r["goals_minus_xg"], reverse=True)
    return table[:top] if top else table


def generate_insights(rows, min_shots: int = 30) -> list[str]:
    """Plain-English, data-backed observations for a shot set.

    Every sentence is computed from the rows passed in (so a filtered
    view gets filtered insights) and hedged where one season of data
    cannot support a skill claim. Returns [] for an empty set so the
    UI can show its own empty state.
    """
    rows = list(rows)
    if not rows:
        return []
    s = summarise(rows)
    insights = [
        f"{s['shots']:,} shots produced {s['goals']} goals from "
        f"{s['xg']:.1f} xG ({s['goals_minus_xg']:+.1f} vs expectation, "
        f"{s['xg_per_shot']:.3f} xG/shot)."
    ]
    tiers = {t["tier"]: t for t in tier_breakdown(rows)}
    big = tiers["big chance"]
    if big["shots"]:
        insights.append(
            f"Big chances (xG ≥ 0.35) were {big['share_of_shots']:.0%} of "
            f"shots but {big['goals'] / s['goals']:.0%} of goals "
            f"({big['goals']}/{big['shots']} converted) — chance quality, "
            "not volume, drives scoring."
            if s["goals"] else
            f"{big['shots']} big chances (xG ≥ 0.35) produced no goals.")
    headers = [r for r in rows if r.get("body_part") == "Head"]
    feet = [r for r in rows if r.get("body_part") in ("Right Foot",
                                                      "Left Foot")]
    if len(headers) >= 20 and len(feet) >= 20:
        h, f = summarise(headers), summarise(feet)
        insights.append(
            f"Headers averaged {h['xg_per_shot']:.3f} xG/shot vs "
            f"{f['xg_per_shot']:.3f} for footed shots — headed chances "
            "are typically harder, which raw shot counts hide.")
    table = finishing_table(rows, min_shots=min_shots)
    if len(table) >= 2:
        best, worst = table[0], table[-1]
        insights.append(
            f"Biggest finishing overperformance (min. {min_shots} shots): "
            f"{best['player']} {best['goals_minus_xg']:+.1f} "
            f"({best['goals']} goals, {best['xg']:.1f} xG); furthest below "
            f"expectation: {worst['player']} {worst['goals_minus_xg']:+.1f}. "
            "One season mixes finishing, goalkeeping faced and variance — "
            "treat it as a lens, not a skill ranking.")
    penalties = [r for r in rows if r.get("shot_type") == "Penalty"]
    if penalties and len(penalties) < len(rows):
        non_pen = summarise([r for r in rows
                             if r.get("shot_type") != "Penalty"])
        insights.append(
            f"Excluding {len(penalties)} penalties, xG/shot is "
            f"{non_pen['xg_per_shot']:.3f}; penalties flatter both volume "
            "and conversion if left in.")
    return insights
