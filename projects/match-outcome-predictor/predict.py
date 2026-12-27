#!/usr/bin/env python3
"""CLI: python predict.py "Arsenal" "Chelsea"
Outputs Home/Draw/Away probabilities from the trained model (model.pkl)
plus a simple Poisson expected-goals / most-likely scoreline estimate.
Team names must match football-data.co.uk names (e.g. Man City, Man United,
Tottenham, Nott'm Forest). Run train_predictor.py first."""
import math, pickle, sys
from pathlib import Path

BASE = Path(__file__).resolve().parent

def poisson(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)

def main():
    if len(sys.argv) != 3:
        print(__doc__); print("Teams:", ", ".join(sorted(load()["team_state"]))); return
    home, away = sys.argv[1], sys.argv[2]
    b = load(); state = b["team_state"]
    for t in (home, away):
        if t not in state:
            close = [x for x in state if t.lower() in x.lower()]
            print(f"Unknown team '{t}'. Did you mean: {close or sorted(state)}"); return
    H, A = state[home], state[away]
    hf, af, hh, aa = H["form"], A["away_form"], H["home_form"], A["away_form"]
    # NOTE: form splits mirror train_predictor.feature construction
    hf_all, af_all = H["form"], A["form"]
    x = [[
        H["elo"] + 60 - A["elo"],
        hf_all["pts"] - af_all["pts"], hf_all["gf"] - af_all["gf"],
        hf_all["ga"] - af_all["ga"],
        (hf_all["gf"]-hf_all["ga"]) - (af_all["gf"]-af_all["ga"]),
        hf_all["shots"] - af_all["shots"], hf_all["sot"] - af_all["sot"],
        hh["pts"], aa["pts"], hh["gf"], aa["gf"], hh["ga"], aa["ga"],
        0, H["elo"], A["elo"],
    ]]
    p = b["model"].predict_proba(x)[0]
    order = [list(b["model"].classes_).index(i) for i in range(3)]
    p_home, p_draw, p_away = [float(p[i]) for i in order]
    xg_home = max(0.2, (hh["gf"] + aa["ga"]) / 2)
    xg_away = max(0.2, (aa["gf"] + hh["ga"]) / 2)
    scores = sorted(((poisson(i, xg_home) * poisson(j, xg_away), i, j)
                     for i in range(6) for j in range(6)), reverse=True)
    print(f"{home} vs {away}  (model: {b['best_name']}, ratings as of {b['fetched_at_ist']})")
    print(f"  {home} win : {p_home:.1%}")
    print(f"  Draw       : {p_draw:.1%}")
    print(f"  {away} win : {p_away:.1%}")
    print(f"  Elo: {home} {H['elo']} vs {away} {A['elo']}")
    print(f"  Expected goals (simple Poisson): {xg_home:.2f} - {xg_away:.2f}")
    print("  Most likely scorelines: " +
          ", ".join(f"{i}-{j} ({pr:.1%})" for pr, i, j in scores[:3]))
    print("  Not betting advice.")

def load():
    with open(BASE / "model.pkl", "rb") as f:
        return pickle.load(f)

if __name__ == "__main__":
    main()
