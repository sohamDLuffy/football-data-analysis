#!/usr/bin/env python3
"""End-to-end xG pipeline: fetch -> clean -> train -> evaluate -> dashboard.

Usage:
    python run_pipeline.py              # full run (fetches 380 matches)
    python run_pipeline.py --skip-fetch # reuse data/shots_clean.csv
    python run_pipeline.py --limit-matches 20   # smoke test
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from src.build_dashboard import build_dashboard
from src.data_pipeline import (COMPETITION_NAME, SEASON_NAME, fetch_all_shots)
from src.features import CATEGORICAL_FEATURES, FEATURES, add_engineered_features
from src.train import train_and_evaluate

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-fetch", action="store_true",
                    help="Reuse existing data/shots_clean.csv")
    ap.add_argument("--limit-matches", type=int, default=None)
    args = ap.parse_args()

    fetch_date_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime(
        "%Y-%m-%d %H:%M IST")
    data_path = ROOT / "data" / "shots_clean.csv"
    if args.skip_fetch and data_path.exists():
        # Preserve the original fetch timestamp recorded in metrics.json.
        prev_metrics = ROOT / "metrics.json"
        if prev_metrics.exists():
            fetch_date_ist = json.loads(prev_metrics.read_text())["dataset"]["fetch_date_ist"]
        df = pd.read_csv(data_path)
        # Re-derive engineered columns so code changes are always reflected.
        df = add_engineered_features(df)
        print(f"Loaded {len(df)} shots from {data_path}")
    else:
        df = fetch_all_shots(limit_matches=args.limit_matches)

    print(f"Shots: {len(df)}, goals: {df['is_goal'].sum()}, "
          f"conversion: {df['is_goal'].mean():.3%}, "
          f"penalties: {df['is_penalty'].sum()}, "
          f"headers: {df['is_header'].sum()}, "
          f"one-on-ones: {df['one_on_one'].sum()}")

    result = train_and_evaluate(df)
    shots_oof = result.pop("shots_with_oof")
    test_preds = result.pop("test_predictions")
    players = result.pop("player_table")
    teams = result.pop("team_table")

    metrics = {
        "dataset": {
            "source": "StatsBomb Open Data",
            "source_url": "https://github.com/statsbomb/open-data",
            "competition": COMPETITION_NAME,
            "season": SEASON_NAME,
            "competition_id": 2,
            "season_id": 27,
            "fetch_date_ist": fetch_date_ist,
            "n_matches": int(df["match_id"].nunique()),
            "n_shots": int(len(df)),
            "n_goals": int(df["is_goal"].sum()),
            "goal_rate": round(float(df["is_goal"].mean()), 4),
            "n_penalties": int(df["is_penalty"].sum()),
            "date_range": [str(df["match_date"].min()), str(df["match_date"].max())],
        },
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "leakage_exclusions": ["outcome", "end_location", "statsbomb_xg "
                               "(benchmark only)", "related_events"],
        **result,
        "player_overperformance_min50": players.round(3).to_dict("records"),
        "team_overperformance": teams.round(3).to_dict("records"),
    }

    data_path.parent.mkdir(parents=True, exist_ok=True)
    shots_oof.to_csv(data_path, index=False)
    test_preds.to_csv(ROOT / "data" / "test_predictions.csv", index=False)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ROOT / "dashboard.html").write_text(
        build_dashboard(metrics, shots_oof, players, teams))

    print(f"\nBest model: {metrics['best_model']} "
          f"{metrics['models'][metrics['best_model']]}")
    for p in [data_path, ROOT / "data" / "test_predictions.csv",
              ROOT / "metrics.json", ROOT / "dashboard.html"]:
        print(f"  {p.relative_to(ROOT)}  ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
