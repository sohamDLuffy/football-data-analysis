"""Tests for insights.py (alerts / transfers / filters / watchlist) and the
interactive dashboard features. Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fpl_player_value_analysis as fpl  # noqa: E402
import insights  # noqa: E402


def player(**kw):
    base = dict(player_id=1, name="P", full_name="P P", team="Arsenal",
                position="MID", price_m=5.0, total_points=60, minutes=900,
                points_per_90=6.0, points_per_million=12.0, form=4.0,
                form_per_million=0.8, ownership_pct=20.0, xgi_per_90=0.3,
                status="a", news="")
    base.update(kw)
    return base


# --- fixture parsing: only when data allows --------------------------------
def test_fixture_parsing_variants_and_absence():
    assert insights.parse_fixture_difficulty(player()) is None
    assert insights.parse_fixture_difficulty(
        player(avg_fdr_next5=2.6))["avg_fdr"] == 2.6
    parsed = insights.parse_fixture_difficulty(
        player(fixtures="GW18 vTOT (FDR2); GW19 @CHE (FDR4); GW20 BLANK"))
    assert parsed == {"avg_fdr": 3.0, "fixtures": 2, "blanks": 1}
    assert insights.parse_fixture_difficulty(player(avg_fdr_next5=9)) is None
    assert insights.parse_fixture_difficulty(player(fixtures="")) is None


# --- buy score ---------------------------------------------------------------
def test_buy_score_unavailable_zero_doubtful_halved():
    assert insights.buy_score(player(status="i")) == 0.0
    assert insights.buy_score(player(status="u")) == 0.0
    fit = insights.buy_score(player())
    assert insights.buy_score(player(status="d")) == pytest.approx(fit / 2, abs=0.01)


def test_buy_score_rewards_form_value_xgi_differential_fixtures():
    base = insights.buy_score(player())
    assert insights.buy_score(player(form=8.0, form_per_million=1.6)) > base
    assert insights.buy_score(player(xgi_per_90=0.8)) > base
    assert insights.buy_score(player(ownership_pct=2.0)) > base
    assert insights.buy_score(player(avg_fdr_next5=2.0)) > base
    assert insights.buy_score(player(avg_fdr_next5=4.5)) < base
    # small samples discounted, defenders scored on pts/90 not xGI
    assert insights.buy_score(player(minutes=100)) < base
    assert insights.buy_score(player(position="DEF", points_per_90=7.0)) > \
        insights.buy_score(player(position="DEF", points_per_90=2.0))


# --- alerts ------------------------------------------------------------------
def kinds(p):
    return [a["kind"] for a in insights.player_alerts(p)]


def test_alert_kinds_fire_and_do_not_fire():
    assert "form_surge" in kinds(player(form=7.0))
    assert "form_slump" in kinds(player(form=1.5))
    assert "value" in kinds(player(points_per_million=16.0))
    assert "differential" in kinds(player(ownership_pct=5.0, xgi_per_90=0.6))
    assert "underlying" in kinds(player(xgi_per_90=0.8))
    assert kinds(player()) == []                      # ordinary player: quiet
    assert "differential" not in kinds(player(position="DEF",
                                              ownership_pct=1.0, xgi_per_90=0.9))


def test_unavailable_player_gets_only_status_alert():
    alerts = insights.player_alerts(player(
        status="i", form=9.0, ownership_pct=1.0, xgi_per_90=0.9,
        news="Hamstring injury"))
    assert [a["kind"] for a in alerts] == ["status"]
    assert alerts[0]["severity"] == "high"
    assert "Hamstring" in alerts[0]["reason"]
    doubtful = insights.player_alerts(player(status="d"))
    assert doubtful[0]["severity"] == "medium"


def test_fixture_alerts_only_with_fixture_data():
    assert "fixture_easy" in kinds(player(avg_fdr_next5=2.2))
    assert "fixture_hard" in kinds(player(avg_fdr_next5=4.2))
    assert "fixture_blank" in kinds(player(fixtures="GW18 BLANK; GW19 vTOT (FDR3)"))
    assert not any(k.startswith("fixture") for k in kinds(player()))


def test_alerts_engine_filters_ranks_dedupes_limits():
    pool = [player(player_id=1, name="Hot", form=9.0),
            player(player_id=2, name="FringeInjured", status="i", minutes=100),
            player(player_id=3, name="RegularInjured", status="i",
                   ownership_pct=30.0),
            player(player_id=4, name="Quiet")]
    feed = insights.alerts_engine(pool, limit=10)
    names = [a["name"] for a in feed]
    assert "FringeInjured" not in names       # low-minute status noise filtered
    assert "RegularInjured" in names and "Hot" in names
    assert feed == sorted(feed, key=lambda a: -a["score"])
    assert len(insights.alerts_engine(pool, limit=1)) == 1
    assert insights.alerts_engine(pool, kinds={"status"})[0]["kind"] == "status"
    assert insights.alerts_engine([]) == []


# --- transfer suggestions ------------------------------------------------------
def test_transfer_targets_exclude_unavailable_and_explain():
    pool = [player(player_id=1, name="InjuredStar", status="i", form=9.0,
                   form_per_million=2.0),
            player(player_id=2, name="Target", form=8.0, form_per_million=1.6,
                   ownership_pct=3.0, xgi_per_90=0.7),
            player(player_id=3, name="Meh")]
    [top] = insights.transfer_suggestions(pool, limit=1)
    assert top["in"]["name"] == "Target" and top["action"] == "buy"
    assert any("differential" in r for r in top["reasons"])
    assert all(t["in"]["name"] != "InjuredStar"
               for t in insights.transfer_suggestions(pool))


def test_transfer_swaps_respect_position_bank_and_improvement():
    owned = player(player_id=1, name="Weak", price_m=5.0, form=1.0,
                   form_per_million=0.2)
    pool = [owned,
            player(player_id=2, name="Upgrade", price_m=5.4, form=8.0,
                   form_per_million=1.5),
            player(player_id=3, name="TooDear", price_m=9.0, form=9.0,
                   form_per_million=1.0),
            player(player_id=4, name="WrongPos", position="FWD", price_m=5.0,
                   form=9.0, form_per_million=1.8)]
    swaps = insights.transfer_suggestions(pool, owned_ids=[1], bank_m=0.5)
    assert [s["in"]["name"] for s in swaps] == ["Upgrade"]
    assert swaps[0]["out"]["name"] == "Weak"
    assert swaps[0]["price_delta_m"] == pytest.approx(0.4)
    assert swaps[0]["score_gain"] > 0
    # no bank -> the £5.4m upgrade is unaffordable, no swap offered
    assert insights.transfer_suggestions(pool, owned_ids=[1], bank_m=0.0) == []


# --- filter / sort / search ----------------------------------------------------
def test_filter_players_search_position_price_ownership_status_watchlist():
    pool = [player(player_id=1, name="Haaland", team="Man City",
                   position="FWD", price_m=15.9, ownership_pct=78.0),
            player(player_id=2, name="Cheap", price_m=4.5, ownership_pct=2.0),
            player(player_id=3, name="Hurt", status="i", price_m=4.5, ownership_pct=2.0)]
    assert [p["name"] for p in insights.filter_players(pool, query="haaland")] == ["Haaland"]
    assert [p["name"] for p in insights.filter_players(pool, query="man city")] == ["Haaland"]
    assert {p["name"] for p in insights.filter_players(pool, max_price_m=5.0)} == {"Cheap", "Hurt"}
    assert {p["name"] for p in insights.filter_players(
        pool, max_ownership_pct=10.0)} == {"Cheap", "Hurt"}
    assert {p["name"] for p in insights.filter_players(
        pool, max_price_m=5.0, available_only=True)} == {"Cheap"}
    assert [p["name"] for p in insights.filter_players(
        pool, watchlist_ids=[2], watchlist_only=True)] == ["Cheap"]
    assert insights.filter_players(pool, query="zzz") == []
    with pytest.raises(ValueError):
        insights.filter_players(pool, sort_by="nonsense")


def test_filter_players_sorting_directions():
    pool = [player(player_id=i, name=f"P{i}", price_m=float(i),
                   form=float(i)) for i in (3, 1, 2)]
    assert [p["price_m"] for p in insights.filter_players(
        pool, sort_by="price_m", descending=False)] == [1.0, 2.0, 3.0]
    assert [p["form"] for p in insights.filter_players(
        pool, sort_by="form")] == [3.0, 2.0, 1.0]
    assert len(insights.filter_players(pool, limit=2)) == 2


# --- watchlist -----------------------------------------------------------------
def test_watchlist_toggle_and_prune():
    watch = insights.toggle_watchlist([], 5)
    watch = insights.toggle_watchlist(watch, 7)
    assert watch == [5, 7]
    assert insights.toggle_watchlist(watch, 5) == [7]       # toggle off
    assert insights.toggle_watchlist([5, 5], 7) == [5, 7]   # deduped
    assert insights.toggle_watchlist([], None) == []
    assert insights.prune_watchlist([1, 99, 2],
                                    [player(player_id=1),
                                     player(player_id=2)]) == [1, 2]


# --- dashboard features / accessibility ---------------------------------------
def test_dashboard_has_alerts_transfers_explorer_watchlist_and_a11y():
    html = fpl.render_dashboard([player(name="Star", form=8.0)], [], {},
                                {"fetched_at_ist": "x", "current_gameweek": 17,
                                 "next_gameweek": 18, "player_count": 1,
                                 "eligible_count": 1})
    for marker in ('id="alert-list"', 'id="transfer-list"', 'id="explorer-table"',
                   'id="watchlist"', "localStorage", 'aria-live="polite"',
                   'aria-pressed', "Skip to main content", 'type="search"',
                   "prefers-reduced-motion", "<noscript>", 'id="app-error"',
                   "No players match"):
        assert marker in html, marker
    assert "Star is in form" in html          # embedded Python alerts payload


def test_dashboard_escapes_player_names_in_js_rendering():
    evil = player(name='<img src=x onerror=alert(1)>')
    html = fpl.render_dashboard([evil], [], {}, {})
    # payload is JSON (script-breakout escaped) and JS renders via esc()
    assert "const esc=" in html and "esc(p.name)" in html
