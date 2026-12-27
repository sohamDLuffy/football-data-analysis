"""Evaluation metrics, calibration and over/under-performance tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_metrics(y_true, y_pred) -> dict:
    """Probabilistic metrics for an xG model. Lower log loss / Brier /
    ECE is better; higher ROC-AUC is better. Accuracy at 0.5 is reported
    for completeness only -- most shots have xG < 0.5, so it is a poor
    headline metric for xG."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-6, 1 - 1e-6)
    calib = calibration_table(y_true, y_pred)
    ece = float((calib["count"] / calib["count"].sum()
                 * (calib["mean_pred"] - calib["observed_rate"]).abs()).sum())
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_pred)), 4),
        "log_loss": round(float(log_loss(y_true, y_pred)), 4),
        "brier": round(float(brier_score_loss(y_true, y_pred)), 4),
        "ece": round(ece, 4),
        "accuracy_at_0_5": round(float(((y_pred >= 0.5) == (y_true == 1)).mean()), 4),
        "mean_pred_xg": round(float(y_pred.mean()), 4),
        "observed_goal_rate": round(float(y_true.mean()), 4),
        "n_shots": int(len(y_true)),
        "n_goals": int(y_true.sum()),
    }


def calibration_table(y_true, y_pred, n_bins: int = 10) -> pd.DataFrame:
    """Decile calibration: shots grouped into equal-count bins by predicted
    xG; a well-calibrated model has mean_pred ~= observed_rate per bin."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=float),
                       "p": np.asarray(y_pred, dtype=float)})
    # Rank-based bins avoid duplicate-edge failures from tied predictions
    # (e.g. the constant baseline).
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    out = (df.groupby("bin")
             .agg(mean_pred=("p", "mean"), observed_rate=("y", "mean"),
                  count=("y", "size"), goals=("y", "sum"))
             .reset_index())
    return out


def over_under_table(df: pd.DataFrame, group_col: str, xg_col: str = "oof_xg",
                     min_shots: int = 1) -> pd.DataFrame:
    """Goals vs expected goals by player/team, using out-of-fold xG so no
    shot is scored by a model that trained on its own match."""
    g = (df.groupby(group_col)
           .agg(shots=("is_goal", "size"), goals=("is_goal", "sum"),
                xg=(xg_col, "sum"), statsbomb_xg=("statsbomb_xg", "sum"))
           .reset_index())
    g = g[g["shots"] >= min_shots].copy()
    g["goals_minus_xg"] = g["goals"] - g["xg"]
    g["xg_per_shot"] = g["xg"] / g["shots"]
    g["conversion"] = g["goals"] / g["shots"]
    return g.sort_values("goals_minus_xg", ascending=False).reset_index(drop=True)
