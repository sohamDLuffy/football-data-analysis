"""Fetch Premier League 2015/16 shots from StatsBomb Open Data.

Data source (real data only, no synthetic rows):
  https://raw.githubusercontent.com/statsbomb/open-data/master/data/...
    competitions.json
    matches/2/27.json          (competition_id=2 Premier League, season_id=27)
    events/{match_id}.json     (one file per match, 380 matches)

Only Shot events are kept; the raw event files (~3 MB each) are parsed in
memory and discarded, so the committed artefact is just the clean shots CSV.
Data provided by StatsBomb -- see https://github.com/statsbomb/open-data
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .features import add_engineered_features, freeze_frame_features

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION_ID = 2   # Premier League
SEASON_ID = 27       # 2015/2016
COMPETITION_NAME = "Premier League"
SEASON_NAME = "2015/2016"


def fetch_json(url: str, retries: int = 3) -> list | dict:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xg-shot-quality-model/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - retry any transient failure
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_matches() -> list[dict]:
    matches = fetch_json(f"{BASE_URL}/matches/{COMPETITION_ID}/{SEASON_ID}.json")
    return sorted(matches, key=lambda m: (m["match_date"], m["match_id"]))


def extract_shots(events: list[dict], match: dict) -> list[dict]:
    """Extract one row per Shot event from a match's event list."""
    by_id = {e["id"]: e for e in events}
    home = match["home_team"]["home_team_name"]
    away = match["away_team"]["away_team_name"]
    rows = []
    for e in events:
        if e["type"]["name"] != "Shot":
            continue
        shot = e["shot"]
        x, y = e["location"]
        team = e["team"]["name"]

        # Assist context from the key pass that created the shot, if any.
        # StatsBomb has no explicit "big chance" flag; `one_on_one` is the
        # closest pre-shot label and is used as the big-chance proxy.
        key_pass = by_id.get(shot.get("key_pass_id", ""))
        assist_type, pass_height, assist_x, assist_y = "None", "None", None, None
        if key_pass is not None:
            p = key_pass.get("pass", {})
            # pass.type is absent for ordinary open-play passes.
            assist_type = (p.get("type") or {}).get("name", "Regular Play")
            pass_height = (p.get("height") or {}).get("name", "Unknown")
            if key_pass.get("location"):
                assist_x, assist_y = key_pass["location"]

        row = {
            "match_id": match["match_id"],
            "match_date": match["match_date"],
            "home_team": home,
            "away_team": away,
            "team": team,
            "opponent": away if team == home else home,
            "player": e["player"]["name"],
            "player_id": e["player"]["id"],
            "minute": e["minute"],
            "period": e["period"],
            "x": x,
            "y": y,
            "body_part": shot["body_part"]["name"],
            "technique": shot["technique"]["name"],
            "shot_type": shot["type"]["name"],
            "play_pattern": e["play_pattern"]["name"],
            "first_time": int(bool(shot.get("first_time", False))),
            "one_on_one": int(bool(shot.get("one_on_one", False))),
            "aerial_won": int(bool(shot.get("aerial_won", False))),
            "under_pressure": int(bool(e.get("under_pressure", False))),
            "has_key_pass": int(key_pass is not None),
            "assist_type": assist_type,
            "pass_height": pass_height,
            "assist_x": assist_x,
            "assist_y": assist_y,
            # Benchmark only -- never a feature (see features.FORBIDDEN_FEATURES)
            "statsbomb_xg": shot.get("statsbomb_xg"),
            "outcome": shot["outcome"]["name"],
            "is_goal": int(shot["outcome"]["name"] == "Goal"),
        }
        row.update(freeze_frame_features(x, y, shot.get("freeze_frame")))
        rows.append(row)
    return rows


def fetch_all_shots(max_workers: int = 16, limit_matches: int | None = None) -> pd.DataFrame:
    if limit_matches is not None and limit_matches < 1:
        # --limit-matches 0 used to be falsy and fetch the full season.
        raise ValueError("limit_matches must be >= 1 (or None for all matches)")
    matches = fetch_matches()
    if limit_matches is not None:
        matches = matches[:limit_matches]
    print(f"{COMPETITION_NAME} {SEASON_NAME}: {len(matches)} matches "
          f"({matches[0]['match_date']} to {matches[-1]['match_date']})")

    def _one(match):
        events = fetch_json(f"{BASE_URL}/events/{match['match_id']}.json")
        return extract_shots(events, match)

    rows: list[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_one, m): m for m in matches}
        for fut in as_completed(futures):
            rows.extend(fut.result())
            done += 1
            if done % 50 == 0 or done == len(matches):
                print(f"  fetched {done}/{len(matches)} matches, {len(rows)} shots so far")

    df = pd.DataFrame(rows)
    df = add_engineered_features(df)
    df = df.sort_values(["match_date", "match_id", "minute"]).reset_index(drop=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="data/shots_clean.csv")
    ap.add_argument("--limit-matches", type=int, default=None,
                    help="Only fetch the first N matches (smoke test)")
    args = ap.parse_args()

    df = fetch_all_shots(limit_matches=args.limit_matches)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} shots ({df['is_goal'].sum()} goals, "
          f"{df['is_goal'].mean():.3%} conversion) to {out} "
          f"({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
