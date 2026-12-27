"""Shot geometry and feature definitions for the xG model.

StatsBomb coordinates: pitch is 120 x 80, attacking left-to-right, so the
goal being attacked is centred at (120, 40). Goal posts are approximated at
(120, 36) and (120, 44) -- the convention used in most StatsBomb xG tutorials
(goal width ~= 8 coordinate units).

Leakage rule: every feature here is knowable *before* the shot is struck.
The shot outcome, end location and StatsBomb's own xG value are never used
as features (StatsBomb xG is kept only as an external benchmark).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

GOAL_X, GOAL_Y = 120.0, 40.0
POST_Y_LOW, POST_Y_HIGH = 36.0, 44.0
# Penalty box in StatsBomb coordinates (approx.): x >= 102, 18 <= y <= 62
BOX_X, BOX_Y_LOW, BOX_Y_HIGH = 102.0, 18.0, 62.0

NUMERIC_FEATURES = [
    "x", "y", "distance_to_goal", "log_distance", "angle_deg",
    "dx_to_goal", "dy_from_centre_abs",
    "assist_x", "assist_y",
    "defenders_in_triangle", "nearest_opponent_dist",
    "gk_dist_to_shooter", "gk_dist_to_goal", "opponents_in_box",
]
BINARY_FEATURES = [
    "first_time", "one_on_one", "aerial_won", "under_pressure",
    "has_key_pass", "is_cutback", "is_header", "is_penalty",
    "inside_box",
]
CATEGORICAL_FEATURES = [
    "body_part", "technique", "shot_type", "play_pattern",
    "assist_type", "pass_height",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# Columns that must never enter the feature matrix.
FORBIDDEN_FEATURES = {"is_goal", "outcome", "statsbomb_xg", "end_location",
                      "shot_end_x", "shot_end_y", "oof_xg", "pred_xg"}


def distance_to_goal(x: float, y: float) -> float:
    """Euclidean distance from (x, y) to the centre of the goal (120, 40)."""
    return math.hypot(GOAL_X - x, GOAL_Y - y)


def shot_angle_deg(x: float, y: float) -> float:
    """Angle (degrees) subtended by the goal posts as seen from (x, y).

    Computed from the vectors to each post via the dot product. A shot on
    the penalty spot (108, 40) sees roughly 36.9 degrees of goal; the same
    distance from a tight wide position sees far less.
    """
    v1 = (GOAL_X - x, POST_Y_LOW - y)
    v2 = (GOAL_X - x, POST_Y_HIGH - y)
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 == 0 or n2 == 0:  # standing exactly on a post
        return 0.0
    cosang = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    cosang = max(-1.0, min(1.0, cosang))  # clip float drift
    return math.degrees(math.acos(cosang))


def _point_in_triangle(px, py, ax, ay, bx, by, cx, cy) -> bool:
    """Barycentric-sign point-in-triangle test (edges inclusive)."""
    def sign(x1, y1, x2, y2, x3, y3):
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)

    d1 = sign(px, py, ax, ay, bx, by)
    d2 = sign(px, py, bx, by, cx, cy)
    d3 = sign(px, py, cx, cy, ax, ay)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def freeze_frame_features(x: float, y: float, freeze_frame: list | None) -> dict:
    """Pre-shot defensive context from the StatsBomb freeze frame.

    All quantities describe the moment the shot is taken, so they are
    legitimate xG features (StatsBomb's own model uses freeze frames too).
    Missing frames yield NaNs, which the training pipeline imputes.
    """
    out = {
        "defenders_in_triangle": np.nan,
        "nearest_opponent_dist": np.nan,
        "gk_dist_to_shooter": np.nan,
        "gk_dist_to_goal": np.nan,
        "opponents_in_box": np.nan,
    }
    if not freeze_frame:
        return out
    # Skip malformed entries (no location) rather than crashing the pipeline;
    # StatsBomb frames always carry a location, so this only guards bad input.
    opponents = [p for p in freeze_frame
                 if not p.get("teammate") and p.get("location")]
    if not opponents:
        return out

    out["defenders_in_triangle"] = sum(
        1 for p in opponents
        if (p.get("position") or {}).get("name") != "Goalkeeper"
        and _point_in_triangle(
            p["location"][0], p["location"][1],
            x, y, GOAL_X, POST_Y_LOW, GOAL_X, POST_Y_HIGH)
    )
    out["nearest_opponent_dist"] = min(
        math.hypot(p["location"][0] - x, p["location"][1] - y)
        for p in opponents
    )
    out["opponents_in_box"] = sum(
        1 for p in opponents
        if p["location"][0] >= BOX_X and BOX_Y_LOW <= p["location"][1] <= BOX_Y_HIGH
    )
    gks = [p for p in opponents
           if (p.get("position") or {}).get("name") == "Goalkeeper"]
    if gks:
        gx, gy = gks[0]["location"]
        out["gk_dist_to_shooter"] = math.hypot(gx - x, gy - y)
        out["gk_dist_to_goal"] = distance_to_goal(gx, gy)
    return out


def is_cutback(shot_x: float, assist_x: float | None) -> int:
    """Cutback proxy: the assist came from the byline zone (x >= 114, the
    six-yard-box edge), deeper than where the shot was taken -- the classic
    pulled-back pass geometry. Receiver location (x, y, angle) is modelled
    separately, so this flag captures the pass direction, not just position."""
    if assist_x is None or pd.isna(assist_x):
        return 0
    return int(assist_x >= 114.0 and assist_x > shot_x)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived geometry/binary columns to a raw shots dataframe."""
    df = df.copy()
    df["distance_to_goal"] = [distance_to_goal(x, y) for x, y in zip(df["x"], df["y"])]
    df["angle_deg"] = [shot_angle_deg(x, y) for x, y in zip(df["x"], df["y"])]
    df["log_distance"] = np.log1p(df["distance_to_goal"])
    df["dx_to_goal"] = GOAL_X - df["x"]
    df["dy_from_centre_abs"] = (df["y"] - GOAL_Y).abs()
    df["inside_box"] = (
        (df["x"] >= BOX_X) & (df["y"] >= BOX_Y_LOW) & (df["y"] <= BOX_Y_HIGH)
    ).astype(int)
    df["is_header"] = (df["body_part"] == "Head").astype(int)
    df["is_penalty"] = (df["shot_type"] == "Penalty").astype(int)
    df["is_cutback"] = [is_cutback(sx, ax) for sx, ax in zip(df["x"], df["assist_x"])]
    for col in BINARY_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)
    return df


def build_X(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix, asserting no leakage columns sneak in."""
    leaked = FORBIDDEN_FEATURES.intersection(FEATURES)
    assert not leaked, f"Leakage features present: {leaked}"
    X = df[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].fillna("Unknown").astype(str)
    return X
