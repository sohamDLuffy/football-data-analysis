#!/usr/bin/env python3
"""CLI: python predict.py "Arsenal" "Chelsea"
Outputs Home/Draw/Away probabilities from the trained model (model.pkl)
plus a simple Poisson expected-goals / most-likely scoreline estimate.
Team names must match football-data.co.uk names (e.g. Man City, Man United,
Tottenham, Nott'm Forest). Run train_predictor.py first to create model.pkl
(it is generated locally and not committed to the repo)."""
import math, pickle, sys
from pathlib import Path

BASE = Path(__file__).resolve().parent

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

def main():
    if len(sys.argv) != 3:
        print(__doc__)
        try:
            print("Teams:", ", ".join(sorted(load()["team_state"])))
        except FileNotFoundError:
            print("model.pkl not found - run train_predictor.py first.")
        raise SystemExit(2)
    home, away = sys.argv[1], sys.argv[2]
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
    p = b["model"].predict_proba([fixture_features(H, A)])[0]
    order = [list(b["model"].classes_).index(i) for i in range(3)]
    p_home, p_draw, p_away = [float(p[i]) for i in order]
    xg_home, xg_away = expected_goals(H, A)
    scores = scoreline_probs(xg_home, xg_away)
    print(f"{home} vs {away}  (model: {b['best_name']}, ratings as of {b['fetched_at_ist']})")
    print(f"  {home} win : {p_home:.1%}")
    print(f"  Draw       : {p_draw:.1%}")
    print(f"  {away} win : {p_away:.1%}")
    print(f"  Elo: {home} {H['elo']} vs {away} {A['elo']}")
    print(f"  Expected goals (simple Poisson): {xg_home:.2f} - {xg_away:.2f}")
    print("  Most likely scorelines: " +
          ", ".join(f"{i}-{j} ({pr:.1%})" for pr, i, j in scores[:3]))
    print("  Not betting advice.")

if __name__ == "__main__":
    main()
