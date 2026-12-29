#!/usr/bin/env python3
"""CLI: python predict.py "Arsenal" "Chelsea" [--home-advantage 0]
       [--elo-shift -80] [--form-shift 0.5] [--attack-shift 0.3]
Outputs Home/Draw/Away probabilities from the trained model (model.pkl)
plus a simple Poisson expected-goals / most-likely scoreline estimate,
confidence band, risk flags and top explanatory factors. The optional
flags are what-if scenario adjustments (see whatif.py): home advantage
in Elo points (60 = model default, 0 = neutral venue), an Elo shift for
the home team, and home form / attack deltas per game.
Team names must match football-data.co.uk names (e.g. Man City, Man United,
Tottenham, Nott'm Forest). Run train_predictor.py first to create model.pkl
(it is generated locally and not committed to the repo)."""
import argparse, json, math, pickle, sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import whatif  # noqa: E402  (pure logic, stdlib only)

def poisson(k, lam):
    if k < 0 or lam < 0:
        raise ValueError("poisson requires k >= 0 and lam >= 0")
    return math.exp(-lam) * lam ** k / math.factorial(k)

def fixture_features(H, A):
    """Feature vector in train_predictor.FEATURES order (rest_diff unknown
    for a future fixture, so 0 = equal rest)."""
    hf, af = H["form"], A["form"]          # overall last-5 form
    hh, aa = H["home_form"], A["away_form"]  # home/away splits
    return [
        H["elo"] + 60 - A["elo"],          # elo_diff (+60 home advantage)
        hf["pts"] - af["pts"], hf["gf"] - af["gf"],
        hf["ga"] - af["ga"],
        (hf["gf"] - hf["ga"]) - (af["gf"] - af["ga"]),
        hf["shots"] - af["shots"], hf["sot"] - af["sot"],
        hh["pts"], aa["pts"], hh["gf"], aa["gf"], hh["ga"], aa["ga"],
        0, H["elo"], A["elo"],
    ]

def expected_goals(H, A):
    """Simple Poisson inputs from home/away scoring/conceding splits."""
    hh, aa = H["home_form"], A["away_form"]
    return (max(0.2, (hh["gf"] + aa["ga"]) / 2),
            max(0.2, (aa["gf"] + hh["ga"]) / 2))

def scoreline_probs(xg_home, xg_away, max_goals=5):
    """Independent-Poisson scoreline grid, most likely first.
    Probabilities sum to <1: scorelines above max_goals are truncated."""
    return sorted(((poisson(i, xg_home) * poisson(j, xg_away), i, j)
                   for i in range(max_goals + 1)
                   for j in range(max_goals + 1)), reverse=True)

def load():
    with open(BASE / "model.pkl", "rb") as f:
        return pickle.load(f)

def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="predict.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("home", nargs="?")
    parser.add_argument("away", nargs="?")
    parser.add_argument("--home-advantage", type=float, default=60.0,
                        help="Elo points for home advantage (0-120, "
                             "default 60; 0 = neutral venue)")
    parser.add_argument("--elo-shift", type=float, default=0.0,
                        help="Elo points added to the home team (-200..200)")
    parser.add_argument("--form-shift", type=float, default=0.0,
                        help="home last-5 points/game delta (-1..1)")
    parser.add_argument("--attack-shift", type=float, default=0.0,
                        help="home goals/game delta (-1..1)")
    return parser.parse_args(argv)


def main():
    args = parse_args(sys.argv[1:])
    if not args.home or not args.away:
        print(__doc__)
        try:
            print("Teams:", ", ".join(sorted(load()["team_state"])))
        except FileNotFoundError:
            print("model.pkl not found - run train_predictor.py first.")
        raise SystemExit(2)
    home, away = args.home, args.away
    adjustments = {"home_advantage": args.home_advantage,
                   "elo_shift": args.elo_shift,
                   "form_shift": args.form_shift,
                   "attack_shift": args.attack_shift}
    try:
        adjustments = whatif.validate_adjustments(adjustments)
    except ValueError as exc:
        print(f"Invalid what-if adjustment: {exc}")
        raise SystemExit(2) from None
    if home == away:
        print(f"Pick two different teams (got '{home}' twice).")
        raise SystemExit(1)
    try:
        b = load()
    except FileNotFoundError:
        print("model.pkl not found - run train_predictor.py first "
              "(it fetches the data, trains the model and saves model.pkl).")
        raise SystemExit(1)
    state = b["team_state"]
    for t in (home, away):
        if t not in state:
            close = [x for x in state if t.lower() in x.lower()]
            print(f"Unknown team '{t}'. Did you mean: {close or sorted(state)}")
            raise SystemExit(1)
    H, A = state[home], state[away]
    features = whatif.apply_whatif(fixture_features(H, A), adjustments)
    p = b["model"].predict_proba([features])[0]
    order = [list(b["model"].classes_).index(i) for i in range(3)]
    p_home, p_draw, p_away = [float(p[i]) for i in order]
    xg_home, xg_away = whatif.adjusted_expected_goals(
        *expected_goals(H, A), adjustments)
    scores = scoreline_probs(xg_home, xg_away)
    conf = whatif.confidence_band(p_home, p_draw, p_away)
    changed = {k: v for k, v in adjustments.items()
               if v != whatif.DEFAULTS[k]}
    print(f"{home} vs {away}  (model: {b['best_name']}, ratings as of {b['fetched_at_ist']})")
    if changed:
        print("  What-if scenario: " + ", ".join(
            f"{k}={v:g}" for k, v in changed.items()))
    print(f"  {home} win : {p_home:.1%}")
    print(f"  Draw       : {p_draw:.1%}")
    print(f"  {away} win : {p_away:.1%}")
    print(f"  Confidence: {conf['band']} (favourite "
          f"{conf['favourite_probability']:.0%}, margin "
          f"{conf['margin']:.0%}, uncertainty {conf['uncertainty']:.2f}/1)")
    for flag in conf["risk_flags"]:
        print(f"  Risk flag: {flag}")
    try:
        calib = json.loads((BASE / "metrics.json").read_text())[
            "calibration_home_win"]
        band = whatif.calibration_band(p_home, calib)
    except (OSError, ValueError, KeyError):
        band = None
    if band:
        print(f"  Calibration check: home-win probabilities in the "
              f"{band['bin']} bin averaged {band['predicted_home']:.1%} "
              f"predicted vs {band['observed_home']:.1%} observed "
              f"(n={band['n']}, test season) - read the headline with "
              "that gap in mind.")
    lr = b.get("lr_params")
    if lr:
        print("  Top factors (logistic home-vs-away log-odds):")
        for f in whatif.explain_factors(features, lr["coef"], lr["mean"],
                                        lr["scale"], lr["classes"]):
            print(f"    {f['label']}: {f['contribution']:+.2f} "
                  f"(favours {f['favours']})")
    print(f"  Elo: {home} {H['elo']} vs {away} {A['elo']}")
    print(f"  Expected goals (simple Poisson): {xg_home:.2f} - {xg_away:.2f}")
    print("  Most likely scorelines: " +
          ", ".join(f"{i}-{j} ({pr:.1%})" for pr, i, j in scores[:3]))
    print("  Not betting advice.")


if __name__ == "__main__":
    main()
