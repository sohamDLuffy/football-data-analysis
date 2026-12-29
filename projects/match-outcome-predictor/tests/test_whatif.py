"""Tests for whatif.py + predict.py what-if CLI flags + dashboard panel."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import predict  # noqa: E402
import whatif  # noqa: E402

BASE = [260.0, 0.4, 0.5, 0.2, 0.3, 3.0, 1.0, 2.0, 1.6,
        2.0, 1.2, 1.0, 1.6, 0.0, 1780.0, 1580.0]


def test_defaults_are_noop_and_input_not_mutated():
    x = list(BASE)
    assert whatif.apply_whatif(x) == BASE
    assert whatif.apply_whatif(x, {}) == BASE
    assert x == BASE


def test_neutral_venue_removes_home_advantage_only():
    out = whatif.apply_whatif(BASE, {"home_advantage": 0})
    assert out[0] == BASE[0] - 60          # elo_diff loses the +60
    assert out[14] == BASE[14]             # raw home Elo unchanged
    assert out[1:] == BASE[1:]


def test_elo_shift_moves_diff_and_home_rating():
    out = whatif.apply_whatif(BASE, {"elo_shift": -80})
    assert out[0] == BASE[0] - 80 and out[14] == BASE[14] - 80


def test_form_shift_clamps_at_perfect_record():
    x = list(BASE); x[7] = 2.9                     # home_form_pts
    out = whatif.apply_whatif(x, {"form_shift": 1.0})
    assert out[7] == 3.0
    assert out[1] == pytest.approx(BASE[1] + 0.1)  # only real headroom counts


def test_attack_shift_moves_gf_and_gd_and_floors_at_zero():
    out = whatif.apply_whatif(BASE, {"attack_shift": 0.3})
    assert out[9] == pytest.approx(2.3)
    assert out[2] == pytest.approx(BASE[2] + 0.3)
    assert out[4] == pytest.approx(BASE[4] + 0.3)
    weak = list(BASE); weak[9] = 0.2
    out = whatif.apply_whatif(weak, {"attack_shift": -1.0})
    assert out[9] == 0.0 and out[2] == pytest.approx(BASE[2] - 0.2)


@pytest.mark.parametrize("adj", [
    {"home_advantage": 121}, {"home_advantage": -1}, {"elo_shift": 201},
    {"form_shift": 1.1}, {"attack_shift": float("nan")},
    {"rest_shift": 1}, {"elo_shift": "lots"},
])
def test_invalid_adjustments_rejected(adj):
    with pytest.raises(ValueError):
        whatif.validate_adjustments(adj)


def test_wrong_feature_count_rejected():
    with pytest.raises(ValueError):
        whatif.apply_whatif([1, 2, 3], {})


def test_adjusted_expected_goals_direction_and_floor():
    lh, la = whatif.adjusted_expected_goals(1.8, 1.1, {"attack_shift": 0.4})
    assert lh == pytest.approx(2.2) and la == pytest.approx(1.1)
    lh, la = whatif.adjusted_expected_goals(1.8, 1.1, {"home_advantage": 0})
    assert lh < 1.8 and la > 1.1           # neutral venue helps away side
    lh, la = whatif.adjusted_expected_goals(0.2, 0.2, {"elo_shift": -200,
                                                       "attack_shift": -1})
    assert lh >= 0.05 and la >= 0.05


def test_explain_factors_exact_log_odds_decomposition():
    coef = [[0.0] * 16, [0.0] * 16, [0.0] * 16]
    coef[0][0], coef[2][0] = 0.8, -0.4     # elo_diff drives home vs away
    coef[0][1], coef[2][1] = -0.3, 0.3     # form diff against home here
    factors = whatif.explain_factors(BASE, coef, [0] * 16, [100] + [1] * 15)
    assert factors[0]["feature"] == "elo_diff"
    assert factors[0]["contribution"] == pytest.approx((0.8 + 0.4) * 2.6)
    assert factors[0]["favours"] == "home"
    form = next(f for f in factors if f["feature"] == "form_pts_diff")
    assert form["contribution"] == pytest.approx(-0.6 * 0.4)
    assert form["favours"] == "away"
    assert all(f["label"] for f in factors)


def test_explain_factors_validates_inputs():
    with pytest.raises(ValueError):
        whatif.explain_factors(BASE, [[0] * 16] * 3, [0] * 16, [1] * 16,
                               classes=("H", "D"))
    with pytest.raises(ValueError):
        whatif.explain_factors(BASE, [[0] * 16] * 3, [0] * 16, [0] * 16)


@pytest.mark.parametrize("probs,band", [
    ((0.40, 0.30, 0.30), "low"), ((0.50, 0.27, 0.23), "moderate"),
    ((0.65, 0.20, 0.15), "high"), ((0.80, 0.12, 0.08), "very high"),
])
def test_confidence_bands(probs, band):
    assert whatif.confidence_band(*probs)["band"] == band


def test_confidence_risk_flags():
    coin = whatif.confidence_band(0.36, 0.33, 0.31)
    assert coin["favourite"] == "home"
    assert any("coin-flip" in f for f in coin["risk_flags"])
    assert any("draw risk" in f for f in coin["risk_flags"])
    assert any("upset risk" in f for f in coin["risk_flags"])
    strong = whatif.confidence_band(0.82, 0.10, 0.08)
    assert any("over-confidence" in f for f in strong["risk_flags"])
    assert strong["uncertainty"] < coin["uncertainty"]
    with pytest.raises(ValueError):
        whatif.confidence_band(1.2, 0, 0)
    with pytest.raises(ValueError):
        whatif.confidence_band(0, 0, 0)


CALIB = [{"bin": "0.0-0.2", "n": 31, "pred_home": 0.154,
          "actual_home": 0.129},
         {"bin": "0.4-0.6", "n": 142, "pred_home": 0.503,
          "actual_home": 0.415}]


def test_calibration_band_lookup_and_no_extrapolation():
    band = whatif.calibration_band(0.52, CALIB)
    assert band["bin"] == "0.4-0.6" and band["n"] == 142
    assert band["gap"] == pytest.approx(0.088)
    assert whatif.calibration_band(0.95, CALIB) is None   # no bin -> None
    assert whatif.calibration_band(0.5, []) is None
    with pytest.raises(ValueError):
        whatif.calibration_band(1.5, CALIB)


class CapturingModel:
    classes_ = [0, 1, 2]
    seen = None

    def predict_proba(self, x):
        CapturingModel.seen = list(x[0])
        return [[0.5, 0.3, 0.2]]


def _state(elo=1700.0):
    form = dict(pts=2.0, gf=2.0, ga=1.0, shots=12.0, sot=4.0)
    return {"elo": elo, "form": dict(form), "home_form": dict(form),
            "away_form": dict(form)}


def _bundle():
    return {"model": CapturingModel(), "best_name": "Dummy",
            "fetched_at_ist": "test",
            "team_state": {"Arsenal": _state(), "Chelsea": _state(1500.0)},
            "lr_params": {"coef": [[0.1] * 16, [0.0] * 16, [-0.1] * 16],
                          "mean": [0] * 16, "scale": [1] * 16,
                          "classes": ["H", "D", "A"]}}


def test_cli_whatif_flags_reach_model_and_output(monkeypatch, capsys):
    monkeypatch.setattr(predict, "load", _bundle)
    monkeypatch.setattr(sys, "argv",
                        ["predict.py", "Arsenal", "Chelsea",
                         "--home-advantage", "0", "--elo-shift", "-50"])
    predict.main()
    out = capsys.readouterr().out
    # elo_diff = 1700 + 0 - 1500 - 50
    assert CapturingModel.seen[0] == pytest.approx(150.0)
    assert "What-if scenario" in out and "home_advantage=0" in out
    assert "Confidence:" in out and "Top factors" in out
    assert "Most likely scorelines" in out


def test_cli_rejects_out_of_range_flag(monkeypatch, capsys):
    monkeypatch.setattr(predict, "load", _bundle)
    monkeypatch.setattr(sys, "argv",
                        ["predict.py", "Arsenal", "Chelsea",
                         "--elo-shift", "999"])
    with pytest.raises(SystemExit) as exc:
        predict.main()
    assert exc.value.code != 0
    assert "Invalid what-if" in capsys.readouterr().out


def test_dashboard_panel_present_and_accessible():
    html = (ROOT / "predictor_dashboard.html").read_text()
    panel = (ROOT / "whatif_panel.html").read_text()
    for fragment in (html, panel):
        assert 'id="what-if"' in fragment
        assert 'for="wi-home-adv"' in fragment
        assert 'aria-live="polite"' in fragment
        assert 'id="wi-reset"' in fragment
    assert 'href="#what-if"' in html       # nav reaches the new section
