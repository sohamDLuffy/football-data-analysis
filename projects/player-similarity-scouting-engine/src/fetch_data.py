"""Fetch the official Fantasy Premier League bootstrap-static payload.

The endpoint is public and needs no key. We use only the standard library
for the HTTP call so the fetch step has no extra dependency.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
IST = ZoneInfo("Asia/Kolkata")


def fetch_bootstrap(url: str = BOOTSTRAP_URL, timeout: int = 30) -> dict:
    """Return the parsed bootstrap-static JSON document."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "player-similarity-scouting-engine/1.0 (portfolio project)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def snapshot_metadata(data: dict, fetched_at: datetime | None = None) -> dict:
    """Provenance for one snapshot: when it was fetched and which GW it is."""
    fetched_at = fetched_at or datetime.now(IST)
    events = data.get("events", [])

    def _gw(flag: str):
        for event in events:
            if event.get(flag):
                return {"id": event["id"], "name": event["name"],
                        "finished": bool(event.get("finished")),
                        "deadline_time_utc": event.get("deadline_time")}
        return None

    return {
        "source": "Official Fantasy Premier League API (bootstrap-static)",
        "source_url": BOOTSTRAP_URL,
        "fetched_at_ist": fetched_at.strftime("%Y-%m-%d %H:%M:%S IST"),
        "fetched_at_iso": fetched_at.isoformat(),
        "current_gameweek": _gw("is_current"),
        "next_gameweek": _gw("is_next"),
        "previous_gameweek": _gw("is_previous"),
        "total_players_in_api": data.get("total_players"),
        "players_in_payload": len(data.get("elements", [])),
        "teams_in_payload": len(data.get("teams", [])),
    }
