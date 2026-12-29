#!/usr/bin/env python3
"""Pure what-if / explainability logic for the match predictor.

No model, file or network access: every function takes plain numbers and
returns plain data, so the CLI (predict.py), the dashboard JavaScript mirror
and the tests all share one definition of the adjustments.

Adjustments are *scenario* deltas on top of the pre-match feature vector
(train_predictor.FEATURES order), never a claim about team news:

- ``home_advantage``  Elo points for playing at home (model default 60;
  set 0 for a neutral venue, higher for a fortress).
- ``elo_shift``       Elo points added to the home team (e.g. -80 if you
  believe the rating flatters them after a key injury).
- ``form_shift``      Home team's last-5 points-per-game delta (-1..+1);
  applied to the form difference and clamped to the 0..3 pts/game range.
- ``attack_shift``    Home goals-per-game delta (-1..+1); applied to the
  goals-for / goal-difference features, floored at 0 goals/game.
"""
from __future__ import annotations

import math

FEATURES = [
    "elo_diff", "form_pts_diff", "form_gf_diff", "form_ga_diff",
    "form_gd_diff", "form_shots_diff", "form_sot_diff", "home_form_pts",
    "away_form_pts", "home_gf", "away_gf", "home_ga", "away_ga",
    "rest_diff", "elo_home", "elo_away",
]

FEATURE_LABELS = {
    "elo_diff": "Elo edge (incl. home advantage)",
    "form_pts_diff": "Recent points form (last 5)",
    "form_gf_diff": "Recent goals scored (last 5)",
    "form_ga_diff": "Recent goals conceded (last 5)",
    "form_gd_diff": "Recent goal difference (last 5)",
    "form_shots_diff": "Recent shots (last 5)",
    "form_sot_diff": "Recent shots on target (last 5)",
    "home_form_pts": "Home team's home form",
    "away_form_pts": "Away team's away form",
    "home_gf": "Home team's home scoring",
    "away_gf": "Away team's away scoring",
    "home_ga": "Home team's home conceding",
    "away_ga": "Away team's away conceding",
    "rest_diff": "Rest-days edge",
    "elo_home": "Home team Elo rating",
    "elo_away": "Away team Elo rating",
}

DEFAULT_HOME_ADVANTAGE = 60.0
# slider / CLI ranges: wide enough to explore, narrow enough to stay sane
RANGES = {
    "home_advantage": (0.0, 120.0),
    "elo_shift": (-200.0, 200.0),
    "form_shift": (-1.0, 1.0),
    "attack_shift": (-1.0, 1.0),
}
DEFAULTS = {"home_advantage": DEFAULT_HOME_ADVANTAGE, "elo_shift": 0.0,
            "form_shift": 0.0, "attack_shift": 0.0}


def validate_adjustments(adjustments: dict | None) -> dict:
    """Return a complete, in-range adjustment dict or raise ValueError."""
    adj = dict(DEFAULTS)
    for key, value in (adjustments or {}).items():
        if key not in RANGES:
            raise ValueError(f"unknown adjustment {key!r}; "
                             f"expected one of {sorted(RANGES)}")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number, got {value!r}") from None
        lo, hi = RANGES[key]
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{key} must be between {lo:g} and {hi:g}, "
                             f"got {value:g}")
        adj[key] = value
    return adj


def apply_whatif(features, adjustments: dict | None = None) -> list[float]:
    """Apply scenario adjustments to a feature vector (FEATURES order).

    Clamping is accounted for: if home form is already 3.0 pts/game a
    positive form_shift changes nothing, rather than inventing form
    beyond a perfect record. The input list is never mutated.
    """
    if len(features) != len(FEATURES):
        raise ValueError(f"expected {len(FEATURES)} features, "
                         f"got {len(features)}")
    adj = validate_adjustments(adjustments)
    x = [float(v) for v in features]
    if not all(math.isfinite(v) for v in x):
        raise ValueError("features must be finite numbers")
    i = {name: n for n, name in enumerate(FEATURES)}

    elo_delta = (adj["home_advantage"] - DEFAULT_HOME_ADVANTAGE
                 + adj["elo_shift"])
    x[i["elo_diff"]] += elo_delta
    x[i["elo_home"]] += adj["elo_shift"]

    old = x[i["home_form_pts"]]
    new = min(3.0, max(0.0, old + adj["form_shift"]))
    x[i["home_form_pts"]] = new
    x[i["form_pts_diff"]] += new - old

    old = x[i["home_gf"]]
    new = max(0.0, old + adj["attack_shift"])
    x[i["home_gf"]] = new
    x[i["form_gf_diff"]] += new - old
    x[i["form_gd_diff"]] += new - old
    return x


def adjusted_expected_goals(xg_home: float, xg_away: float,
                            adjustments: dict | None = None) -> tuple[float, float]:
    """Shift Poisson goal inputs consistently with the scenario.

    attack_shift moves home goals one-for-one; elo/home-advantage deltas
    move both teams a little (100 Elo ~= 0.15 goals, split between the
    teams) so the scoreline view cannot contradict the probability view.
    """
    adj = validate_adjustments(adjustments)
    elo_delta = (adj["home_advantage"] - DEFAULT_HOME_ADVANTAGE
                 + adj["elo_shift"])
    swing = 0.15 * elo_delta / 100.0
    return (max(0.05, xg_home + adj["attack_shift"] + swing / 2),
            max(0.05, xg_away - swing / 2))


def explain_factors(features, coef, mean, scale, classes=("H", "D", "A"),
                    top: int = 5) -> list[dict]:
    """Top drivers of Home-vs-Away log-odds for the logistic model.

    Contribution = (coef_home - coef_away) * standardised feature value.
    Positive favours the home team, negative the away team. This is an
    exact decomposition of the logistic log-odds gap (minus intercept),
    not a post-hoc approximation.
    """
    if top < 1:
        raise ValueError("top must be >= 1")
    classes = list(classes)
    if "H" not in classes or "A" not in classes:
        raise ValueError("classes must include 'H' and 'A'")
    hi, ai = classes.index("H"), classes.index("A")
    rows = []
    for n, name in enumerate(FEATURES):
        if scale[n] == 0:
            raise ValueError(f"scale for {name} is zero")
        z = (float(features[n]) - float(mean[n])) / float(scale[n])
        contribution = (float(coef[hi][n]) - float(coef[ai][n])) * z
        rows.append({
            "feature": name,
            "label": FEATURE_LABELS[name],
            "value": round(float(features[n]), 3),
            "contribution": round(contribution, 4),
            "favours": ("home" if contribution > 0.005 else
                        "away" if contribution < -0.005 else "neither"),
        })
    rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)
    return rows[:top]


def confidence_band(p_home: float, p_draw: float, p_away: float) -> dict:
    """Confidence / risk read-out from a probability triple.

    Bands are deliberately conservative: even a 60% favourite loses or
    draws 40% of the time, and the test-season calibration showed the
    model over-confident in the middle range, so nothing is "certain".
    """
    probs = [float(p_home), float(p_draw), float(p_away)]
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in probs):
        raise ValueError("probabilities must be in [0, 1]")
    total = sum(probs)
    if total <= 0:
        raise ValueError("probabilities must sum to more than 0")
    probs = [p / total for p in probs]
    names = ["home", "draw", "away"]
    order = sorted(range(3), key=lambda n: probs[n], reverse=True)
    favourite, margin = names[order[0]], probs[order[0]] - probs[order[1]]
    top_p = probs[order[0]]
    band = ("low" if top_p < 0.45 else "moderate" if top_p < 0.60
            else "high" if top_p < 0.75 else "very high")
    entropy = -sum(p * math.log(p) for p in probs if p > 0) / math.log(3)
    flags = []
    if margin < 0.08:
        flags.append("coin-flip: top two outcomes are within 8 points")
    if probs[1] >= 0.27:
        flags.append("draw risk: draw probability is at/above the "
                     "test-season base rate (27.4%)")
    if favourite != "draw" and top_p < 0.50:
        flags.append("upset risk: favourite is still below 50%")
    if top_p >= 0.75:
        flags.append("over-confidence caution: treat 75%+ as 'strong "
                     "favourite', not a near-certainty")
    return {
        "favourite": favourite,
        "favourite_probability": round(top_p, 4),
        "margin": round(margin, 4),
        "band": band,
        "uncertainty": round(entropy, 4),  # 0 = certain, 1 = uniform
        "risk_flags": flags,
    }


def calibration_band(p_home: float, calibration: list[dict]) -> dict | None:
    """Observed home-win rate for the calibration bin containing p_home.

    ``calibration`` rows look like metrics.json's calibration_home_win:
    {"bin": "0.4-0.6", "n": 142, "pred_home": 0.503, "actual_home": 0.415}.
    Returns None when no bin covers the probability (e.g. above 0.8 in
    the test season) instead of extrapolating silently.
    """
    if not 0.0 <= float(p_home) <= 1.0:
        raise ValueError("p_home must be in [0, 1]")
    for row in calibration or []:
        try:
            lo_s, hi_s = str(row["bin"]).split("-")
            lo, hi = float(lo_s), float(hi_s)
        except (KeyError, ValueError):
            continue
        if lo <= p_home < hi or (p_home == hi == 1.0):
            return {
                "bin": row["bin"], "n": row.get("n"),
                "predicted_home": row.get("pred_home"),
                "observed_home": row.get("actual_home"),
                "gap": (round(float(row["pred_home"])
                              - float(row["actual_home"]), 4)
                        if row.get("pred_home") is not None
                        and row.get("actual_home") is not None else None),
            }
    return None
