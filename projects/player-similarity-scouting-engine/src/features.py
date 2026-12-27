"""Per-90 feature engineering and position-relative percentile profiles.

Design choices (documented in the README):
- Minutes threshold: a player needs >= 450 minutes (~5 full matches) to enter
  the pool. Below that, per-90 rates are dominated by noise (one goal in a
  60-minute cameo = 1.5 goals/90).
- Percentiles are computed *within position* (GKP/DEF/MID/FWD), because a
  defender at the 90th percentile for goals is a very different scouting
  signal from a forward at the 90th percentile. 100 = best in position.
  "Lower is better" metrics (goals conceded, xGC, cards) are inverted so
  100 always means best.
- MODEL_FEATURES is the non-redundant subset used for scaling / PCA /
  KMeans / cosine similarity. Derived duplicates (ICT = f(influence,
  creativity, threat), xGI = xG + xA, defensive contribution = f(CBI,
  recoveries, tackles)) and market variables (price, ownership, form) are
  kept in the CSV for context but excluded from the model so they do not
  double-weight one trait or make "similar" mean "similarly priced".
"""
from __future__ import annotations

import pandas as pd

MIN_MINUTES = 450
POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

# raw FPL field -> per-90 column name
PER90_FIELDS = {
    "goals_scored": "goals_per90",
    "assists": "assists_per90",
    "expected_goals": "xg_per90",
    "expected_assists": "xa_per90",
    "expected_goal_involvements": "xgi_per90",
    "threat": "threat_per90",
    "creativity": "creativity_per90",
    "influence": "influence_per90",
    "ict_index": "ict_per90",
    "bps": "bps_per90",
    "bonus": "bonus_per90",
    "clean_sheets": "clean_sheets_per90",
    "goals_conceded": "goals_conceded_per90",
    "expected_goals_conceded": "xgc_per90",
    "saves": "saves_per90",
    "penalties_saved": "penalties_saved_per90",
    "penalties_missed": "penalties_missed_per90",
    "own_goals": "own_goals_per90",
    "yellow_cards": "yellow_cards_per90",
    "red_cards": "red_cards_per90",
    "clearances_blocks_interceptions": "cbi_per90",
    "recoveries": "recoveries_per90",
    "tackles": "tackles_per90",
    "defensive_contribution": "defensive_contribution_per90",
}

MODEL_FEATURES = [
    "goals_per90", "assists_per90", "xg_per90", "xa_per90",
    "threat_per90", "creativity_per90", "influence_per90",
    "bps_per90", "bonus_per90",
    "clean_sheets_per90", "goals_conceded_per90", "xgc_per90",
    "saves_per90", "cbi_per90", "recoveries_per90", "tackles_per90",
    "yellow_cards_per90",
]

# Metrics where a lower raw value is better; percentiles are inverted.
LOWER_IS_BETTER = {
    "goals_conceded_per90", "xgc_per90", "yellow_cards_per90",
    "red_cards_per90", "penalties_missed_per90", "own_goals_per90",
}

PERCENTILE_FEATURES = sorted(set(PER90_FIELDS.values()) | {"points_per90", "minutes"})

# Radar axes = mean of the named position-percentiles (0-100).
RADAR_AXES = {
    "Finishing": ["goals_per90_pct", "xg_per90_pct", "threat_per90_pct"],
    "Creation": ["assists_per90_pct", "xa_per90_pct", "creativity_per90_pct"],
    "Influence": ["influence_per90_pct", "ict_per90_pct", "bps_per90_pct"],
    "Bonus": ["bps_per90_pct", "bonus_per90_pct"],
    "Defensive actions": ["cbi_per90_pct", "recoveries_per90_pct", "tackles_per90_pct"],
    "Solidity": ["clean_sheets_per90_pct", "goals_conceded_per90_pct", "xgc_per90_pct"],
    "Availability": ["minutes_pct"],
    "Output": ["points_per90_pct"],
}


def per90(value: float, minutes: float) -> float:
    """Rate per 90 minutes. Minutes must be positive."""
    if minutes is None or float(minutes) <= 0:
        raise ValueError(f"per90 needs minutes > 0, got {minutes!r}")
    return float(value) * 90.0 / float(minutes)


def build_player_frame(data: dict, min_minutes: int = MIN_MINUTES,
                       current_gw: int | None = None) -> pd.DataFrame:
    """Turn bootstrap-static elements into one row per qualifying player."""
    teams = {t["id"]: t for t in data.get("teams", [])}
    rows = []
    for e in data.get("elements", []):
        minutes = int(e.get("minutes") or 0)
        # Always exclude 0-minute players, even if --min-minutes 0 is passed:
        # their per-90 rates are undefined (division by zero).
        if minutes < max(min_minutes, 1):
            continue
        team = teams.get(e.get("team"), {})
        row = {
            "player_id": e.get("id"),
            "name": e.get("web_name"),
            "full_name": f"{e.get('first_name', '')} {e.get('second_name', '')}".strip(),
            "team": team.get("short_name"),
            "team_name": team.get("name"),
            "position": POSITIONS.get(e.get("element_type"), "UNK"),
            "price": (e.get("now_cost") or 0) / 10.0,
            "ownership_pct": float(e.get("selected_by_percent") or 0),
            "form": float(e.get("form") or 0),
            "status": e.get("status"),
            "minutes": minutes,
            "starts": int(e.get("starts") or 0),
            "total_points": int(e.get("total_points") or 0),
            "points_per90": per90(e.get("total_points") or 0, minutes),
            "goals_total": int(e.get("goals_scored") or 0),
            "assists_total": int(e.get("assists") or 0),
            "clean_sheets_total": int(e.get("clean_sheets") or 0),
            "saves_total": int(e.get("saves") or 0),
        }
        if current_gw:
            # Approx share of available minutes (current GW may be unfinished).
            row["minutes_share"] = min(1.0, minutes / (current_gw * 90.0))
        for raw, col in PER90_FIELDS.items():
            row[col] = per90(float(e.get(raw) or 0), minutes)
        row["goal_involvements_per90"] = row["goals_per90"] + row["assists_per90"]
        row["xg_overperformance_per90"] = row["goals_per90"] - row["xg_per90"]
        row["xa_overperformance_per90"] = row["assists_per90"] - row["xa_per90"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No players meet the {min_minutes}-minute threshold")
    return df.sort_values("total_points", ascending=False).reset_index(drop=True)


def percentile_rank(series: pd.Series, invert: bool = False) -> pd.Series:
    """Percentile (0-100, 100 = best) with average ranks for ties."""
    values = -series if invert else series
    return values.rank(method="average", pct=True) * 100.0


def add_percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """Add `<feature>_pct` columns, ranked within each position group."""
    df = df.copy()
    for feature in PERCENTILE_FEATURES:
        df[f"{feature}_pct"] = df.groupby("position")[feature].transform(
            lambda s, f=feature: percentile_rank(s, invert=f in LOWER_IS_BETTER)
        )
    for axis, cols in RADAR_AXES.items():
        df[f"radar_{axis.lower().replace(' ', '_')}"] = df[cols].mean(axis=1)
    return df
