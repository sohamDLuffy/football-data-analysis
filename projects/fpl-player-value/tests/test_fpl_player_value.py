"""Tests for fpl_player_value_analysis. Run: python -m pytest tests -q"""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fpl_player_value_analysis as fpl  # noqa: E402


def element(**kw):
    base = dict(id=1, web_name="Test", first_name="A", second_name="B", team=1,
                element_type=3, now_cost=55, total_points=110, minutes=900,
                starts=10, goals_scored=5, assists=4, expected_goals="4.50",
                expected_assists="3.00", expected_goal_involvements="7.50",
                form="6.0", selected_by_percent="5.0", clean_sheets=3,
                goals_conceded=10, expected_goals_conceded="9.00", bonus=7,
                status="a", news="")
    base.update(kw)
    return base


def bootstrap(elements, events=None):
    return {"teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}],
            "element_types": [{"id": 1, "singular_name_short": "GKP"},
                              {"id": 2, "singular_name_short": "DEF"},
                              {"id": 3, "singular_name_short": "MID"},
                              {"id": 4, "singular_name_short": "FWD"}],
            "elements": elements,
            "events": events or [], "total_players": 123}


def player(**kw):
    base = dict(name="P", team="Arsenal", position="MID", price_m=5.0,
                total_points=50, minutes=900, goals=1, assists=1, xg=1.0,
                xa=1.0, xgi=2.0, xgi_per_90=0.2, points_per_million=10.0,
                form_per_million=1.0, ownership_pct=5.0, clean_sheets=0,
                xgc=10.0)
    base.update(kw)
    return base


# --- build_players calculations -------------------------------------------
def test_price_and_value_calculations():
    [p] = fpl.build_players(bootstrap([element()]))
    assert p["price_m"] == 5.5                      # API tenths -> £m
    assert p["points_per_million"] == round(110 / 5.5, 2) == 20.0
    assert p["points_per_90"] == 11.0               # 110 pts / 900 mins
    assert p["xgi_per_90"] == 0.75                  # 7.5 xGI / 10 nineties
    assert p["xg_per_90"] == 0.45 and p["xa_per_90"] == 0.3
    assert p["form_per_million"] == round(6.0 / 5.5, 3)
    assert p["team"] == "Arsenal" and p["position"] == "MID"


def test_zero_minutes_and_zero_price_do_not_divide_by_zero():
    [p] = fpl.build_players(bootstrap([element(minutes=0, now_cost=0,
                                               total_points=0)]))
    assert p["points_per_90"] == p["xgi_per_90"] == 0.0
    assert p["points_per_million"] == p["form_per_million"] == 0.0


def test_none_and_string_numeric_fields():
    [p] = fpl.build_players(bootstrap([element(expected_goals=None, form=None,
                                               selected_by_percent=None,
                                               news=None)]))
    assert p["xg"] == 0.0 and p["form"] == 0.0 and p["ownership_pct"] == 0.0
    assert p["news"] == ""


def test_unknown_team_and_position_fall_back():
    [p] = fpl.build_players(bootstrap([element(team=99, element_type=99)]))
    assert p["team"] == "Unknown" and p["position"] == "?"


# --- leaderboards: minutes filter, ownership, sorting ----------------------
def test_minutes_filter_boundary_is_inclusive_at_450():
    rows = [player(name="under", minutes=449, points_per_million=99.0),
            player(name="exact", minutes=450, points_per_million=10.0),
            player(name="over", minutes=451, points_per_million=11.0)]
    names = [p["name"] for p in fpl.leaderboards(rows)["best_value"]]
    assert names == ["over", "exact"]               # 449 excluded, sorted desc


def test_differentials_ownership_strictly_under_10_and_attackers_only():
    rows = [player(name="edge10", ownership_pct=10.0, xgi_per_90=9.0),
            player(name="diff", ownership_pct=9.9, xgi_per_90=0.5),
            player(name="def", position="DEF", ownership_pct=1.0, xgi_per_90=8.0),
            player(name="fwd", position="FWD", ownership_pct=2.0, xgi_per_90=0.6)]
    boards = fpl.leaderboards(rows)
    assert [p["name"] for p in boards["differentials"]] == ["fwd", "diff"]
    assert "def" not in [p["name"] for p in boards["xgi_per_90"]]


def test_leaderboards_sorted_descending_and_capped():
    rows = [player(name=f"p{i}", points_per_million=float(i),
                   total_points=i) for i in range(15)]
    boards = fpl.leaderboards(rows)
    assert len(boards["best_value"]) == 10
    assert [p["points_per_million"] for p in boards["best_value"]] == \
        sorted((p["points_per_million"] for p in boards["best_value"]), reverse=True)
    assert len(boards["most_points"]) == 5
    assert boards["most_points"][0]["name"] == "p14"


def test_leaderboards_empty_input():
    assert all(v == [] for v in fpl.leaderboards([]).values())


# --- team summary -----------------------------------------------------------
def test_team_summary_aggregates_and_xgc_proxy():
    rows = [player(name="gk", position="GKP", minutes=900, xgc=18.0, xg=0.0,
                   xgi=0.0, goals=0, assists=0, total_points=80, clean_sheets=5),
            player(name="def", position="DEF", minutes=450, xgc=9.0, xg=1.0,
                   xgi=2.0, goals=1, assists=1, total_points=60, clean_sheets=4),
            player(name="mid", position="MID", minutes=900, xg=5.0, xgi=7.0,
                   goals=4, assists=3, total_points=90)]
    [t] = fpl.build_team_summary(rows)
    assert t["squad_xg"] == 6.0 and t["squad_xgi"] == 9.0
    assert t["goals_scored_players"] == 5 and t["top_scorer_points"] == 90
    # minutes-weighted mean of defenders' xGC/90: both are 1.8/90 here
    assert t["def_xgc_per_90_proxy"] == pytest.approx(1.8)
    assert t["best_clean_sheets"] == 5


def test_team_summary_no_regular_defenders_gives_none_proxy():
    rows = [player(position="DEF", minutes=449), player(position="MID")]
    [t] = fpl.build_team_summary(rows)
    assert t["def_xgc_per_90_proxy"] is None


def test_team_summary_sorted_by_squad_xgi():
    rows = [player(team="Chelsea", xgi=1.0), player(team="Arsenal", xgi=5.0)]
    assert [t["team"] for t in fpl.build_team_summary(rows)] == ["Arsenal", "Chelsea"]


def test_gameweek_context_missing_current():
    ctx = fpl.gameweek_context(bootstrap([], events=[
        {"id": 1, "is_current": False, "is_next": True, "finished": False}]))
    assert ctx["current_gameweek"] is None and ctx["next_gameweek"] == 1
    assert ctx["last_finished_gameweek"] is None


# --- dashboard / main edge cases -------------------------------------------
def test_dashboard_escapes_script_breakout_in_player_news():
    evil = player(name="Evil", news="</script><script>alert(1)</script>")
    html = fpl.render_dashboard([evil], [], {}, {})
    assert "</script><script>alert(1)" not in html
    assert "<\\/script>" in html


def test_main_handles_no_eligible_players(tmp_path, monkeypatch):
    monkeypatch.setattr(fpl, "fetch_bootstrap",
                        lambda: bootstrap([element(minutes=10)]))
    monkeypatch.setattr(sys, "argv", ["prog", "--outdir", str(tmp_path)])
    fpl.main()  # must not crash on median / empty leaderboards
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["meta"]["eligible_count"] == 0


# --- committed outputs consistency ------------------------------------------
def test_committed_csv_calculations_and_summary():
    rows = list(csv.DictReader(open(ROOT / "players_clean.csv")))
    assert rows
    for r in rows:
        price, pts, mins = float(r["price_m"]), float(r["total_points"]), float(r["minutes"])
        assert float(r["points_per_million"]) == pytest.approx(round(pts / price, 2), abs=0.011)
        if mins:
            assert float(r["xgi_per_90"]) == pytest.approx(
                round(float(r["xgi"]) * 90 / mins, 3), abs=0.0011)
    assert [float(r["total_points"]) for r in rows] == \
        sorted((float(r["total_points"]) for r in rows), reverse=True)
    summary = json.loads((ROOT / "summary.json").read_text())
    eligible = [r for r in rows if float(r["minutes"]) >= fpl.MIN_MINUTES]
    assert summary["meta"]["player_count"] == len(rows)
    assert summary["meta"]["eligible_count"] == len(eligible)
    for board in summary["leaderboards"].values():
        assert all(p["minutes"] >= fpl.MIN_MINUTES for p in board)
    assert all(p["ownership_pct"] < 10 for p in summary["leaderboards"]["differentials"])
    teams = list(csv.DictReader(open(ROOT / "team_summary.csv")))
    assert [float(t["squad_xgi"]) for t in teams] == \
        sorted((float(t["squad_xgi"]) for t in teams), reverse=True)
