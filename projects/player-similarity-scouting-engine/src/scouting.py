"""Pure scouting logic: role-fit, shortlist, filters, comparison.

Works on plain player dicts (the dashboard payload shape: name, team,
position, price, minutes, points_per90, archetype, radar[8]) so it is
unit-testable without pandas and mirrored exactly by dashboard JS.
There is no age field in the FPL snapshot, so value filtering uses
price (and points-per-£m) — labelled as such, never dressed up as age.
"""
from __future__ import annotations

import csv
import io
import json

RADAR_AXES = ["Finishing", "Creation", "Influence", "Bonus",
              "Defensive actions", "Solidity", "Availability", "Output"]

# Role templates: weights over radar axes (percentiles, 100 = best in
# position). Weights sum to 1; a role-fit score is the weighted mean
# percentile, so 80 means "80th-percentile profile for this role".
ROLE_TEMPLATES = {
    "Penalty-box finisher": {"Finishing": 0.40, "Output": 0.25,
                             "Influence": 0.15, "Bonus": 0.10,
                             "Availability": 0.10},
    "Creator / playmaker": {"Creation": 0.40, "Influence": 0.20,
                            "Output": 0.20, "Bonus": 0.10,
                            "Availability": 0.10},
    "All-round attacker": {"Finishing": 0.25, "Creation": 0.25,
                           "Output": 0.25, "Influence": 0.15,
                           "Availability": 0.10},
    "Defensive anchor": {"Defensive actions": 0.35, "Solidity": 0.35,
                         "Influence": 0.15, "Availability": 0.15},
    "Clean-sheet defender": {"Solidity": 0.40, "Defensive actions": 0.20,
                             "Bonus": 0.15, "Availability": 0.15,
                             "Influence": 0.10},
    "Shot-stopper (GKP)": {"Solidity": 0.30, "Influence": 0.25,
                           "Bonus": 0.20, "Availability": 0.25},
}
ROLES_BY_POSITION = {
    "FWD": ["Penalty-box finisher", "All-round attacker", "Creator / playmaker"],
    "MID": ["Creator / playmaker", "All-round attacker",
            "Penalty-box finisher", "Defensive anchor"],
    "DEF": ["Clean-sheet defender", "Defensive anchor", "Creator / playmaker"],
    "GKP": ["Shot-stopper (GKP)", "Clean-sheet defender"],
}
SHORTLIST_FIELDS = ["name", "team", "position", "price", "minutes",
                    "points_per90", "similarity", "archetype", "role_fit",
                    "value_per_million"]


def _radar(player) -> list[float]:
    radar = player.get("radar")
    if not radar or len(radar) != len(RADAR_AXES):
        raise ValueError(f"{player.get('name', 'player')} has no "
                         f"{len(RADAR_AXES)}-axis radar profile")
    values = [float(v) for v in radar]
    if any(not 0.0 <= v <= 100.0 for v in values):
        raise ValueError("radar percentiles must be in [0, 100]")
    return values


def role_fit(player, role: str) -> dict:
    """Weighted-percentile fit (0-100) of a player to a role template."""
    if role not in ROLE_TEMPLATES:
        raise ValueError(f"unknown role {role!r}; "
                         f"expected one of {sorted(ROLE_TEMPLATES)}")
    radar = dict(zip(RADAR_AXES, _radar(player)))
    weights = ROLE_TEMPLATES[role]
    score = sum(radar[axis] * w for axis, w in weights.items())
    drivers = sorted(
        ({"axis": axis, "percentile": radar[axis],
          "contribution": round(radar[axis] * w, 2)}
         for axis, w in weights.items()),
        key=lambda d: d["contribution"], reverse=True)
    band = ("elite fit" if score >= 80 else "strong fit" if score >= 65
            else "workable fit" if score >= 50 else "poor fit")
    return {"role": role, "score": round(score, 1), "band": band,
            "drivers": drivers,
            "weakest": min(drivers, key=lambda d: d["percentile"])}


def best_role(player) -> dict:
    """Highest-fitting role among those sensible for the position."""
    roles = ROLES_BY_POSITION.get(player.get("position"),
                                  list(ROLE_TEMPLATES))
    return max((role_fit(player, r) for r in roles),
               key=lambda r: r["score"])


def value_per_million(player) -> float | None:
    """Points/90 per £1m — a value lens, not a quality measure."""
    price = float(player.get("price") or 0)
    if price <= 0 or player.get("points_per90") is None:
        return None
    return round(float(player["points_per90"]) / price, 3)


def filter_players(players, max_price=None, min_minutes=None,
                   position=None, min_value=None, role=None,
                   min_role_fit=None) -> list:
    """Apply scout filters; None means 'no constraint' for each.

    Role-fit filtering needs radar data: players without it are
    excluded (not silently passed) when a role filter is active.
    """
    out = []
    for p in players:
        if max_price is not None and float(p["price"]) > max_price:
            continue
        if min_minutes is not None and int(p["minutes"]) < min_minutes:
            continue
        if position and p.get("position") != position:
            continue
        if min_value is not None:
            v = value_per_million(p)
            if v is None or v < min_value:
                continue
        if role is not None:
            try:
                fit = role_fit(p, role)["score"]
            except ValueError:
                continue
            if min_role_fit is not None and fit < min_role_fit:
                continue
            p = {**p, "role_fit": fit}
        out.append(p)
    return out


def compare_players(a, b) -> dict:
    """Axis-by-axis radar comparison plus headline deltas (a minus b)."""
    ra, rb = _radar(a), _radar(b)
    axes = [{"axis": axis, "a": ra[i], "b": rb[i],
             "delta": round(ra[i] - rb[i], 1),
             "leader": (a["name"] if ra[i] > rb[i] else
                        b["name"] if rb[i] > ra[i] else "tied")}
            for i, axis in enumerate(RADAR_AXES)]
    return {
        "a": a["name"], "b": b["name"], "axes": axes,
        "axes_won": {a["name"]: sum(1 for x in axes
                                    if x["leader"] == a["name"]),
                     b["name"]: sum(1 for x in axes
                                    if x["leader"] == b["name"])},
        "price_delta": round(float(a["price"]) - float(b["price"]), 1),
        "points_per90_delta": round(float(a["points_per90"])
                                    - float(b["points_per90"]), 2),
        "minutes_delta": int(a["minutes"]) - int(b["minutes"]),
        "same_position": a.get("position") == b.get("position"),
        "note": ("Percentiles are within position, so cross-position "
                 "radar gaps are not like-for-like."
                 if a.get("position") != b.get("position") else
                 "Same-position percentiles: like-for-like comparison."),
    }


class Shortlist:
    """Ordered, de-duplicated scout shortlist with CSV/JSON export.

    Identity is (name, team): FPL web names repeat across teams, so
    name alone would silently merge different players.
    """

    def __init__(self):
        self._items: dict[tuple, dict] = {}

    @staticmethod
    def _key(player) -> tuple:
        if not player.get("name") or not player.get("team"):
            raise ValueError("shortlist entries need name and team")
        return (str(player["name"]), str(player["team"]))

    def add(self, player, role: str | None = None) -> bool:
        """Add a player; False if already shortlisted (no duplicates)."""
        key = self._key(player)
        if key in self._items:
            return False
        entry = {f: player.get(f) for f in SHORTLIST_FIELDS}
        entry["value_per_million"] = value_per_million(player)
        if role is not None:
            entry["role_fit"] = role_fit(player, role)["score"]
            entry["role"] = role
        elif player.get("radar"):
            fit = best_role(player)
            entry["role_fit"], entry["role"] = fit["score"], fit["role"]
        self._items[key] = entry
        return True

    def remove(self, name: str, team: str) -> bool:
        return self._items.pop((str(name), str(team)), None) is not None

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, player) -> bool:
        try:
            return self._key(player) in self._items
        except ValueError:
            return False

    def items(self) -> list[dict]:
        return [dict(v) for v in self._items.values()]

    def to_json(self) -> str:
        return json.dumps(self.items(), indent=2, ensure_ascii=False)

    def to_csv(self) -> str:
        buf = io.StringIO()
        fields = SHORTLIST_FIELDS + ["role"]
        writer = csv.DictWriter(buf, fieldnames=fields,
                                extrasaction="ignore")
        writer.writeheader()
        for entry in self.items():
            writer.writerow({f: ("" if entry.get(f) is None
                                 else entry.get(f)) for f in fields})
        return buf.getvalue()
