"""Fetch live data from the official Fantasy Premier League API.

Endpoints (public, no auth):
  https://fantasy.premierleague.com/api/bootstrap-static/
  https://fantasy.premierleague.com/api/fixtures/
Only the Python standard library is used for HTTP so the project's single
third-party dependency is PuLP.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
USER_AGENT = "fpl-squad-optimiser/1.0 (portfolio project)"


def _get_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed official URL
        return json.loads(resp.read().decode("utf-8"))


def fetch_live() -> dict:
    """Return {'bootstrap': ..., 'fixtures': ..., 'retrieved_at': iso str}."""
    return {
        "bootstrap": _get_json(BOOTSTRAP_URL),
        "fixtures": _get_json(FIXTURES_URL),
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": [BOOTSTRAP_URL, FIXTURES_URL],
    }


def current_and_next_gw(bootstrap: dict) -> tuple[int | None, int]:
    """Current GW (is_current) and next GW (is_next, else current+1)."""
    current = next((e["id"] for e in bootstrap["events"] if e.get("is_current")), None)
    nxt = next((e["id"] for e in bootstrap["events"] if e.get("is_next")), None)
    if nxt is None:
        nxt = (current or 0) + 1
    return current, nxt
