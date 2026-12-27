"""Tests for train_predictor + predict. Run: python -m pytest tests -q
(requires requirements.txt: pandas, numpy, scikit-learn)"""
import csv
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import predict  # noqa: E402  (stdlib only)

train = pytest.importorskip("train_predictor")


def state(elo=1600.0, pts=2.0, gf=2.0, ga=1.0, shots=12.0, sot=4.0):
    form = dict(pts=pts, gf=gf, ga=ga, shots=shots, sot=sot)
    return {"elo": elo, "form": dict(form), "home_form": dict(form),
            "away_form": dict(form), "last_match": "2026-12-20"}


def matches(rows):
    """rows: (date, home, away, hg, ag) -> DataFrame like clean() output."""
    pd = train.pd
    df = pd.DataFrame([{
        "date": d, "season": "2025-26", "season_code": "2526",
        "home_team": h, "away_team": a, "home_goals": hg, "away_goals": ag,
        "result": "H" if hg > ag else "D" if hg == ag else "A",
        "home_shots": 10.0, "away_shots": 8.0, "home_sot": 4.0,
        "away_sot": 3.0, "_dt": pd.Timestamp(d)} for d, h, a, hg, ag in rows])
    return df


# --- Poisson scorelines -----------------------------------------------------
def test_poisson_known_values_and_sums_to_one():
    assert predict.poisson(0, 1.5) == pytest.approx(math.exp(-1.5))
    assert predict.poisson(2, 1.5) == pytest.approx(math.exp(-1.5) * 1.5**2 / 2)
    assert sum(predict.poisson(k, 2.2) for k in range(30)) == pytest.approx(1.0, abs=1e-9)
    assert predict.poisson(0, 0.0) == 1.0


def test_poisson_rejects_negative_inputs():
    with pytest.raises(ValueError):
        predict.poisson(1, -0.5)
    with pytest.raises(ValueError):
        predict.poisson(-1, 1.0)


def test_scoreline_grid_probabilities():
    scores = predict.scoreline_probs(2.2, 1.2)
    total = sum(p for p, _, _ in scores)
    assert 0.95 < total <= 1.0            # 6x6 grid truncates the tail
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= i <= 5 and 0 <= j <= 5 for _, i, j in scores)
    # implied H/D/A from the grid also sums to the grid total
    h = sum(p for p, i, j in scores if i > j)
    d = sum(p for p, i, j in scores if i == j)
    a = sum(p for p, i, j in scores if i < j)
    assert h + d + a == pytest.approx(total)
    assert h > a                          # higher home xG -> more home wins


# --- predict.py feature vector / CLI ---------------------------------------
def test_fixture_features_match_training_feature_order():
    home, away = state(elo=1700.0), state(elo=1500.0, pts=1.0)
    x = predict.fixture_features(home, away)
    assert len(x) == len(train.FEATURES) == 16
    by_name = dict(zip(train.FEATURES, x))
    assert by_name["elo_diff"] == 1700 + 60 - 1500   # +60 home advantage
    assert by_name["elo_home"] == 1700 and by_name["elo_away"] == 1500
    assert by_name["form_pts_diff"] == 1.0
    assert by_name["rest_diff"] == 0                 # unknown at predict time


def test_expected_goals_floor():
    weak = state(gf=0.0, ga=0.0)
    assert predict.expected_goals(weak, weak) == (0.2, 0.2)


class DummyModel:
    classes_ = [0, 1, 2]
    def predict_proba(self, x):
        assert len(x[0]) == 16
        return [[0.5, 0.3, 0.2]]


def bundle():
    return {"model": DummyModel(), "best_name": "Dummy",
            "fetched_at_ist": "test",
            "team_state": {"Arsenal": state(), "Chelsea": state(elo=1500.0)}}


def run_cli(monkeypatch, argv, b=None):
    monkeypatch.setattr(sys, "argv", ["predict.py", *argv])
    if b is not None:
        monkeypatch.setattr(predict, "load", lambda: b)
    return predict.main()


def test_cli_probabilities_sum_to_100(monkeypatch, capsys):
    run_cli(monkeypatch, ["Arsenal", "Chelsea"], bundle())
    out = capsys.readouterr().out
    assert "50.0%" in out and "30.0%" in out and "20.0%" in out
    assert "Most likely scorelines" in out


def test_cli_rejects_same_team(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, ["Arsenal", "Arsenal"], bundle())
    assert exc.value.code != 0
    assert "different" in capsys.readouterr().out.lower()


def test_cli_unknown_team_exits_nonzero_with_suggestion(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, ["Arsen", "Chelsea"], bundle())
    assert exc.value.code != 0
    assert "Arsenal" in capsys.readouterr().out


def test_cli_missing_model_is_friendly_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(predict, "BASE", tmp_path)   # no model.pkl here
    monkeypatch.setattr(sys, "argv", ["predict.py", "Arsenal", "Chelsea"])
    with pytest.raises(SystemExit) as exc:
        predict.main()
    assert exc.value.code != 0
    assert "train_predictor.py" in capsys.readouterr().out


def test_cli_usage_without_model_does_not_traceback(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(predict, "BASE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["predict.py"])
    with pytest.raises(SystemExit):
        predict.main()
    assert "Arsenal" in capsys.readouterr().out or "CLI" in capsys.readouterr().out


# --- Elo + leakage ----------------------------------------------------------
def test_first_match_features_are_pre_match_defaults_no_leakage():
    feats, _ = train.build_features(matches([("2025-08-01", "A", "B", 5, 0)]))
    row = feats.iloc[0]
    assert row.elo_home == 1500 and row.elo_away == 1500 and row.elo_diff == 60
    assert row.form_pts_diff == 0 and row.rest_diff == 0  # defaults, not the 5-0


def test_elo_update_direction_zero_sum_and_goal_diff_multiplier():
    _, st1 = train.build_features(matches([("2025-08-01", "A", "B", 1, 0)]))
    _, st4 = train.build_features(matches([("2025-08-01", "A", "B", 4, 0)]))
    exp_h = 1 / (1 + 10 ** (-60 / 400))
    assert st1["A"]["elo"] == pytest.approx(1500 + 20 * (1 - exp_h), abs=0.05)
    assert st4["A"]["elo"] == pytest.approx(1500 + 35 * (1 - exp_h), abs=0.05)
    for st in (st1, st4):  # zero-sum: winner's gain == loser's loss
        assert st["A"]["elo"] + st["B"]["elo"] == pytest.approx(3000, abs=0.11)
        assert st["A"]["elo"] > 1500 > st["B"]["elo"]


def test_elo_draw_between_equals_moves_toward_home_team_down():
    # home team expected >0.5 with +60, so a draw costs it Elo
    _, st = train.build_features(matches([("2025-08-01", "A", "B", 1, 1)]))
    assert st["A"]["elo"] < 1500 < st["B"]["elo"]


def test_features_use_only_prior_matches():
    rows = [("2025-08-01", "A", "B", 3, 0), ("2025-08-08", "A", "B", 0, 0)]
    feats, _ = train.build_features(matches(rows))
    second = feats.iloc[1]
    assert second.elo_home > 1500 and second.elo_away < 1500
    assert second.form_pts_diff == 3.0       # A won (3pts), B lost (0)
    assert second.home_form_pts == 3.0 and second.away_form_pts == 0.0


def test_form_window_is_last_five():
    rows = [(f"2025-08-{d:02d}", "A", "B", 1, 0) for d in (1, 3, 5, 7, 9)]
    rows.append(("2025-08-11", "A", "B", 0, 1))          # 6th: a loss
    rows.append(("2025-08-13", "A", "B", 0, 0))
    feats, _ = train.build_features(matches(rows))
    # last-5 before match 7: W W W W L -> (3*4+0)/5 ; B: L L L L W -> 3/5
    assert feats.iloc[6].form_pts_diff == pytest.approx(12 / 5 - 3 / 5)


def test_rest_days_capped_at_21_and_floored_at_0():
    rows = [("2025-08-01", "A", "B", 1, 0), ("2025-08-02", "C", "D", 1, 0),
            ("2025-10-01", "A", "C", 1, 0)]
    feats, _ = train.build_features(matches(rows))
    # A rested 61 days -> capped 21; C rested 60 -> capped 21; diff 0
    assert feats.iloc[2].rest_diff == 0


def test_agg_empty_and_all_nan_columns_fall_back_to_defaults():
    assert train.agg([]) == train.DEFAULTS
    out = train.agg([[3, 2, 0, float("nan"), float("nan")],
                     [1, 1, 1, float("nan"), 2.0]])
    assert out["pts"] == 2.0 and out["shots"] == train.DEFAULTS["shots"]
    assert out["sot"] == 2.0
    assert all(math.isfinite(v) for v in out.values())


def test_no_leakage_feature_names():
    forbidden = {"home_goals", "away_goals", "result", "FTHG", "FTAG", "FTR"}
    assert not (set(train.FEATURES) & forbidden)


def test_clean_sorts_dates_and_handles_missing_shot_columns():
    pd = train.pd
    raw = pd.DataFrame({
        "Date": ["16/08/2025", "15/08/2025"],   # dayfirst
        "HomeTeam": ["B", "A"], "AwayTeam": ["C", "D"],
        "FTHG": [1, 2], "FTAG": [1, 0], "FTR": ["D", "H"],
        "season": ["2025-26"] * 2, "season_code": ["2526"] * 2})
    out = train.clean(raw)                       # no HS/AS/HST/AST columns
    assert list(out.home_team) == ["A", "B"]     # chronological
    assert out.home_shots.isna().all()


def test_fetch_all_seasons_failing_raises_clear_error(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(train.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="no seasons"):
        train.fetch()


def test_brier_and_evaluate_known_values():
    import numpy as np
    y = np.array([0, 2])
    p = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert train.brier(y, p) == 0.0
    ev = train.evaluate("x", y, p)
    assert ev["accuracy"] == 1.0 and ev["log_loss"] == pytest.approx(0.0, abs=1e-6)


# --- committed outputs consistency ------------------------------------------
def test_committed_metrics_and_predictions_consistent():
    metrics = json.loads((ROOT / "metrics.json").read_text())
    pred = list(csv.DictReader(open(ROOT / "test_predictions.csv")))
    assert len(pred) == metrics["test_n"]
    cls = ["H", "D", "A"]
    for r in pred:
        probs = [float(r[k]) for k in ("p_home", "p_draw", "p_away")]
        assert sum(probs) == pytest.approx(1.0, abs=1e-9)
        assert r["predicted"] == cls[max(range(3), key=lambda i: probs[i])]
        assert (r["correct"] == "True") == (r["predicted"] == r["result"])
    best = next(r for r in metrics["results"] if r["model"] == metrics["best_model"])
    acc = sum(r["correct"] == "True" for r in pred) / len(pred)
    assert acc == pytest.approx(best["accuracy"], abs=1e-4)
    cm = [[sum(1 for r in pred if r["result"] == a and r["predicted"] == b)
           for b in cls] for a in cls]
    assert cm == best["confusion_matrix"]
    for r in metrics["results"]:
        total = sum(sum(row) for row in r["confusion_matrix"])
        diag = sum(r["confusion_matrix"][i][i] for i in range(3))
        assert total == metrics["test_n"]
        assert diag / total == pytest.approx(r["accuracy"], abs=1e-4)
    assert sum(x["importance"] for x in metrics["feature_importance_rf"]) == \
        pytest.approx(1.0, abs=1e-3)
    assert metrics["features"] == train.FEATURES
    matches_rows = list(csv.DictReader(open(ROOT / "matches_clean.csv")))
    assert len(matches_rows) == metrics["total_matches"]
    assert all(r["result"] == ("H" if int(r["home_goals"]) > int(r["away_goals"])
                                else "D" if r["home_goals"] == r["away_goals"] else "A")
               for r in matches_rows)
