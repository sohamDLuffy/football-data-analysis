#!/usr/bin/env python3
"""
Premier League match outcome predictor (Home / Draw / Away).

Data: football-data.co.uk Premier League (E0) CSVs, fetched live.
Features are strictly pre-match: rolling last-5 form, home/away splits,
chronological Elo, rest days. Chronological split: train 2019-20..2024-25,
test 2025-26 (latest complete season in the fetched data at build time).
2026-27 partial season, if present, is used only to refresh current team
ratings for predict.py -- never for training/evaluation claims.
"""
import json, math, pickle, urllib.request
from collections import defaultdict, deque
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
SEASONS = ["1819","1920","2021","2122","2223","2324","2425","2526","2627"]
SEASON_LABEL = {s: f"20{s[:2]}-{s[2:]}" for s in SEASONS}
TRAIN_SEASONS = ["1920","2021","2122","2223","2324","2425"]
TEST_SEASON = "2526"
URL = "https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
CLASSES = ["H", "D", "A"]  # Home win, Draw, Away win

FEATURES = [
    "elo_diff", "form_pts_diff", "form_gf_diff", "form_ga_diff",
    "form_gd_diff", "form_shots_diff", "form_sot_diff",
    "home_form_pts", "away_form_pts", "home_gf", "away_gf",
    "home_ga", "away_ga", "rest_diff", "elo_home", "elo_away",
]
DEFAULTS = dict(pts=1.20, gf=1.20, ga=1.40, shots=11.0, sot=3.5)


def fetch():
    frames, sources = [], []
    for s in SEASONS:
        url = URL.format(season=s)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
            from io import BytesIO
            df = pd.read_csv(BytesIO(raw), encoding="latin-1", on_bad_lines="skip")
        except Exception as e:
            print(f"skip {s}: {e}"); continue
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
        df["season"] = SEASON_LABEL[s]; df["season_code"] = s
        frames.append(df); sources.append({"season": SEASON_LABEL[s], "url": url, "rows": int(len(df))})
        print(s, len(df))
    if not frames:
        raise RuntimeError("no seasons could be fetched from football-data.co.uk")
    return pd.concat(frames, ignore_index=True), sources


def clean(df):
    df["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    out = pd.DataFrame({
        "date": df["date"].dt.date, "season": df["season"],
        "home_team": df["HomeTeam"], "away_team": df["AwayTeam"],
        "home_goals": df["FTHG"].astype(int), "away_goals": df["FTAG"].astype(int),
        "result": df["FTR"],
        "home_shots": pd.to_numeric(df.get("HS"), errors="coerce"),
        "away_shots": pd.to_numeric(df.get("AS"), errors="coerce"),
        "home_sot": pd.to_numeric(df.get("HST"), errors="coerce"),
        "away_sot": pd.to_numeric(df.get("AST"), errors="coerce"),
    })
    out["season_code"] = df["season_code"].values
    out["_dt"] = df["date"].values
    return out


def agg(hist):
    if not hist:
        return dict(DEFAULTS)
    a = np.array(hist, dtype=float)  # pts, gf, ga, shots, sot
    keys = ["pts", "gf", "ga", "shots", "sot"]
    out = {}
    for j, key in enumerate(keys):
        col = a[:, j][~np.isnan(a[:, j])]
        # e.g. shots missing for every match in the window -> league default,
        # never NaN (Logistic Regression / Random Forest cannot take NaN)
        out[key] = float(col.mean()) if len(col) else DEFAULTS[key]
    return out


def build_features(matches):
    """Chronological feature engineering. Features computed BEFORE updating
    state with the match result -> no leakage."""
    elo = defaultdict(lambda: 1500.0)
    form = defaultdict(lambda: deque(maxlen=5))       # all matches
    home_form = defaultdict(lambda: deque(maxlen=5))  # home matches only
    away_form = defaultdict(lambda: deque(maxlen=5))  # away matches only
    last_date = {}
    rows = []
    for _, m in matches.iterrows():
        h, a, dt = m.home_team, m.away_team, pd.Timestamp(m._dt)
        hf, af = agg(form[h]), agg(form[a])
        hh, aa = agg(home_form[h]), agg(away_form[a])
        rest_h = max(0, min((dt - last_date[h]).days, 21)) if h in last_date else 7
        rest_a = max(0, min((dt - last_date[a]).days, 21)) if a in last_date else 7
        rows.append({
            "date": m.date, "season": m.season, "season_code": m.season_code,
            "home_team": h, "away_team": a, "result": m.result,
            "home_goals": m.home_goals, "away_goals": m.away_goals,
            "elo_diff": (elo[h] + 60) - elo[a],  # +60 home advantage
            "elo_home": elo[h], "elo_away": elo[a],
            "form_pts_diff": hf["pts"] - af["pts"],
            "form_gf_diff": hf["gf"] - af["gf"],
            "form_ga_diff": hf["ga"] - af["ga"],
            "form_gd_diff": (hf["gf"]-hf["ga"]) - (af["gf"]-af["ga"]),
            "form_shots_diff": hf["shots"] - af["shots"],
            "form_sot_diff": hf["sot"] - af["sot"],
            "home_form_pts": hh["pts"], "away_form_pts": aa["pts"],
            "home_gf": hh["gf"], "away_gf": aa["gf"],
            "home_ga": hh["ga"], "away_ga": aa["ga"],
            "rest_diff": rest_h - rest_a,
        })
        # --- update state AFTER features (Elo K=20, goal-diff multiplier) ---
        exp_h = 1 / (1 + 10 ** (-((elo[h] + 60) - elo[a]) / 400))
        score_h = 1.0 if m.result == "H" else 0.5 if m.result == "D" else 0.0
        gd = abs(m.home_goals - m.away_goals)
        k = 20 * (1 + 0.25 * max(gd - 1, 0))
        elo[h] += k * (score_h - exp_h); elo[a] -= k * (score_h - exp_h)
        hp = 3 if m.result == "H" else 1 if m.result == "D" else 0
        ap = 3 if m.result == "A" else 1 if m.result == "D" else 0
        form[h].append([hp, m.home_goals, m.away_goals, m.home_shots, m.home_sot])
        form[a].append([ap, m.away_goals, m.home_goals, m.away_shots, m.away_sot])
        home_form[h].append([hp, m.home_goals, m.away_goals, m.home_shots, m.home_sot])
        away_form[a].append([ap, m.away_goals, m.home_goals, m.away_shots, m.away_sot])
        last_date[h] = dt; last_date[a] = dt
    state = {}
    for t in sorted(set(matches.home_team) | set(matches.away_team)):
        state[t] = {"elo": round(float(elo[t]), 1), "form": agg(form[t]),
                    "home_form": agg(home_form[t]), "away_form": agg(away_form[t]),
                    "last_match": str(last_date[t].date()) if t in last_date else None}
    return pd.DataFrame(rows), state


def brier(y, p):
    oh = np.zeros_like(p); oh[np.arange(len(y)), y] = 1
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def evaluate(name, y, p):
    pred = p.argmax(axis=1)
    return {"model": name, "accuracy": round(float(accuracy_score(y, pred)), 4),
            "log_loss": round(float(log_loss(y, p, labels=[0,1,2])), 4),
            "brier": round(brier(y, p), 4),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0,1,2]).tolist()}


def main():
    ist = timezone(timedelta(hours=5, minutes=30))
    fetched_at = datetime.now(ist).strftime("%Y-%m-%d %H:%M IST")
    raw, sources = fetch()
    matches = clean(raw)
    matches.drop(columns=["_dt"]).to_csv(BASE / "matches_clean.csv", index=False)
    feats, team_state = build_features(matches)

    train = feats[feats.season_code.isin(TRAIN_SEASONS)]
    test = feats[feats.season_code == TEST_SEASON]
    Xtr, ytr = train[FEATURES].values, train.result.map({c:i for i,c in enumerate(CLASSES)}).values
    Xte, yte = test[FEATURES].values, test.result.map({c:i for i,c in enumerate(CLASSES)}).values
    print(f"train {len(train)} test {len(test)} fetched {fetched_at}")
    if train.empty or test.empty:
        raise RuntimeError(f"empty split (train={len(train)}, test={len(test)}); "
                           "check TRAIN_SEASONS/TEST_SEASON against fetched data")

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0)),
        "Random Forest": RandomForestClassifier(n_estimators=500, max_depth=8,
            min_samples_leaf=10, random_state=42, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300,
            learning_rate=0.05, max_depth=3, random_state=42),
    }
    results, probs = [], {}
    for name, model in models.items():
        model.fit(Xtr, ytr); p = model.predict_proba(Xte)
        # align columns to H,D,A order
        order = [list(model.classes_).index(i) for i in range(3)]
        p = p[:, order]; probs[name] = p
        results.append(evaluate(name, yte, p)); print(results[-1])

    # Baselines
    p_home = np.tile([1.0, 0.0, 0.0], (len(yte), 1))
    results.append({"model": "Baseline: always Home", 
        "accuracy": round(float(accuracy_score(yte, np.zeros(len(yte), dtype=int))), 4),
        "log_loss": None, "brier": round(brier(yte, p_home), 4),
        "confusion_matrix": confusion_matrix(yte, np.zeros(len(yte),dtype=int), labels=[0,1,2]).tolist()})
    elo_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    elo_model.fit(train[["elo_diff"]].values, ytr)
    p_elo = elo_model.predict_proba(test[["elo_diff"]].values)
    p_elo = p_elo[:, [list(elo_model.classes_).index(i) for i in range(3)]]
    results.append(evaluate("Baseline: Elo-only logistic", yte, p_elo))
    probs["Baseline: Elo-only logistic"] = p_elo
    models["Baseline: Elo-only logistic"] = elo_model

    # Deployed model = best full-feature model by log loss (baselines reported for honesty)
    best = min([r for r in results[:3]], key=lambda r: r["log_loss"])
    best_name = best["model"]
    print("best:", best_name)

    # Calibration note: predicted vs actual home-win rate in deciles (best model)
    p_best = probs[best_name]
    calib = []
    for lo in np.arange(0, 1, 0.2):
        # last bin is closed so a predicted probability of exactly 1.0 counts
        mask = (p_best[:,0] >= lo) & (p_best[:,0] < lo + 0.2 if lo < 0.8
                                       else p_best[:,0] <= 1.0)
        if mask.sum() >= 10:
            calib.append({"bin": f"{lo:.1f}-{lo+0.2:.1f}", "n": int(mask.sum()),
                          "pred_home": round(float(p_best[mask,0].mean()),3),
                          "actual_home": round(float((yte[mask]==0).mean()),3)})

    # Feature importance (Random Forest) + logistic coefficients
    rf = models["Random Forest"]
    importance = sorted(zip(FEATURES, rf.feature_importances_.tolist()),
                        key=lambda x: -x[1])
    lr = models["Logistic Regression"]
    scaler, clf = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
    lr_params = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                 "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(),
                 "classes": [CLASSES[i] for i in clf.classes_]}

    # Test predictions table
    pred_df = test[["date","home_team","away_team","home_goals","away_goals","result"]].copy()
    pred_df["p_home"], pred_df["p_draw"], pred_df["p_away"] = p_best[:,0], p_best[:,1], p_best[:,2]
    pred_df["predicted"] = [CLASSES[i] for i in p_best.argmax(axis=1)]
    pred_df["correct"] = pred_df.predicted == pred_df.result
    pred_df.to_csv(BASE / "test_predictions.csv", index=False)
    test.head(20).to_csv(BASE / "features_sample.csv", index=False)

    metrics = {
        "fetched_at_ist": fetched_at, "sources": sources,
        "total_matches": int(len(matches)),
        "train_seasons": [SEASON_LABEL[s] for s in TRAIN_SEASONS],
        "test_season": SEASON_LABEL[TEST_SEASON],
        "train_n": int(len(train)), "test_n": int(len(test)),
        "features": FEATURES, "results": results, "best_model": best_name,
        "feature_importance_rf": [{"feature": f, "importance": round(v,4)} for f,v in importance],
        "calibration_home_win": calib,
        "test_result_distribution": test.result.value_counts(normalize=True).round(3).to_dict(),
    }
    (BASE / "metrics.json").write_text(json.dumps(metrics, indent=2))

    bundle = {"model": models[best_name], "best_name": best_name,
              "features": FEATURES, "classes": CLASSES,
              "team_state": team_state, "defaults": DEFAULTS,
              "lr_params": lr_params, "fetched_at_ist": fetched_at}
    with open(BASE / "model.pkl", "wb") as f:
        pickle.dump(bundle, f)

    make_dashboard(metrics, pred_df, team_state, lr_params)
    print(json.dumps(metrics, indent=2)[:2000])


def make_dashboard(metrics, pred_df, team_state, lr_params):
    teams = sorted(team_state)
    # Only current-ish teams (played in test season or later) for picker
    recent = sorted(set(pred_df.home_team) | set(pred_df.away_team))
    data = {"metrics": metrics, "teams": recent,
            "team_state": {t: team_state[t] for t in recent},
            "lr": lr_params,
            "predictions": pred_df.round(3).astype(str).values.tolist()}
    panel = (BASE / "whatif_panel.html").read_text()
    section, _, script = panel.partition("<script>")
    html = (DASHBOARD.replace("__DATA__", json.dumps(data))
            .replace("</main>", section + "</main>")
            .replace("</body>", "<script>" + script + "</body>"))
    (BASE / "predictor_dashboard.html").write_text(html)


DASHBOARD = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Premier League Match Outcome Predictor</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#0f1226;color:#eef}
header{padding:28px;background:linear-gradient(120deg,#37003c,#00ff85);color:#fff}
header h1{margin:0} main{max-width:1100px;margin:auto;padding:20px}
.card{background:#1a1e3d;border-radius:14px;padding:18px;margin:16px 0}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:7px;text-align:left;border-bottom:1px solid #333a6b}
.bar{height:14px;background:#00ff85;border-radius:4px}.row{display:flex;gap:10px;align-items:center;margin:5px 0}
.lab{width:170px;font-size:13px}select,button{padding:10px;border-radius:8px;font-size:15px}
button{background:#00ff85;border:0;font-weight:700;cursor:pointer}.muted{color:#aab;font-size:13px}
.big{font-size:26px;font-weight:800}
</style></head><body>
<header><h1>⚽ Premier League Match Outcome Predictor</h1>
<p>Python + Machine Learning · Home / Draw / Away probabilities · Portfolio project by Soham Dhuri</p></header>
<main>
<div class="card"><h2>Try a fixture</h2>
<label for="home">Home team</label> <select id="home"></select> vs <label for="away">Away team</label> <select id="away"></select>
<button type="button" onclick="predict()">Predict</button>
<div id="out" style="margin-top:14px" aria-live="polite"></div>
<p class="muted">Interactive picker uses embedded team Elo/form ratings with the trained logistic-regression
coefficients (approximation of the full pipeline, rest days = equal). Not betting advice.</p></div>
<div class="card"><h2>Model comparison (test season)</h2><div id="models"></div><p class="muted" id="meta"></p></div>
<div class="card"><h2>Feature importance (Random Forest)</h2><div id="imp"></div></div>
<div class="card"><h2>Methodology</h2><p>Real Premier League results from football-data.co.uk.
Pre-match features only: rolling last-5 form (points, goals, shots, shots on target), home/away splits,
chronological Elo ratings (+60 home advantage), rest days. Features are computed before each match is
added to team history, so there is no leakage. Chronological split: train on earlier seasons, test on the
latest complete season.</p>
<h3>Limitations</h3><p>Football is low-scoring and draws are hard to predict; no line-ups, injuries,
transfers or xG. Probabilities are estimates, not certainties. <b>Not betting advice.</b></p></div>
<div class="card"><h2>Test-season predictions</h2><div style="overflow:auto;max-height:480px"><table id="preds"></table></div></div>
</main><script>
const D=__DATA__, M=D.metrics;
const hs=document.getElementById('home'), as=document.getElementById('away');
D.teams.forEach(t=>{hs.add(new Option(t));as.add(new Option(t));});
hs.value=D.teams.includes('Arsenal')?'Arsenal':D.teams[0];
as.value=D.teams.includes('Chelsea')?'Chelsea':D.teams[1];
function feats(h,a){const H=D.team_state[h],A=D.team_state[a],hf=H.form,af=A.form,hh=H.home_form,aa=A.away_form;
return [H.elo+60-A.elo,hf.pts-af.pts,hf.gf-af.gf,hf.ga-af.ga,(hf.gf-hf.ga)-(af.gf-af.ga),
hf.shots-af.shots,hf.sot-af.sot,hh.pts,aa.pts,hh.gf,aa.gf,hh.ga,aa.ga,0,H.elo,A.elo];}
function predict(){const h=hs.value,a=as.value;if(h===a){out.innerHTML='Pick two different teams.';return;}
const x=feats(h,a),lr=D.lr;let s=lr.coef.map((c,i)=>lr.intercept[i]+c.reduce((t,v,j)=>t+v*(x[j]-lr.mean[j])/lr.scale[j],0));
let p={};lr.classes.forEach((c,i)=>p[c]=Math.exp(s[i]));let tot=p.H+p.D+p.A;
let H=D.team_state[h],A=D.team_state[a];
let xgh=Math.max(.2,(H.home_form.gf+A.away_form.ga)/2),xga=Math.max(.2,(A.away_form.gf+H.home_form.ga)/2);
out.innerHTML=`<div class="big">${h} ${(100*p.H/tot).toFixed(1)}% · Draw ${(100*p.D/tot).toFixed(1)}% · ${a} ${(100*p.A/tot).toFixed(1)}%</div>
<p>Elo: ${h} ${H.elo} vs ${a} ${A.elo} · Expected goals (simple Poisson inputs): ${xgh.toFixed(2)} – ${xga.toFixed(2)}</p>`;}
predict();
document.getElementById('meta').textContent=`Data fetched ${M.fetched_at_ist} · ${M.total_matches} matches · Train ${M.train_seasons.join(', ')} (n=${M.train_n}) · Test ${M.test_season} (n=${M.test_n}) · Best: ${M.best_model}`;
document.getElementById('models').innerHTML='<table><tr><th>Model</th><th>Accuracy</th><th>Log loss</th><th>Brier</th></tr>'+
M.results.map(r=>`<tr><td>${r.model}</td><td>${(r.accuracy*100).toFixed(1)}%</td><td>${r.log_loss??'—'}</td><td>${r.brier}</td></tr>`).join('')+'</table>';
let mx=M.feature_importance_rf[0].importance;
document.getElementById('imp').innerHTML=M.feature_importance_rf.slice(0,10).map(f=>
`<div class="row"><div class="lab">${f.feature}</div><div class="bar" style="width:${Math.round(420*f.importance/mx)}px"></div>${f.importance}</div>`).join('');
document.getElementById('preds').innerHTML='<tr><th>Date</th><th>Match</th><th>Score</th><th>Actual</th><th>P(H)</th><th>P(D)</th><th>P(A)</th><th>Pred</th><th>✓</th></tr>'+
D.predictions.map(r=>`<tr><td>${r[0]}</td><td>${r[1]} v ${r[2]}</td><td>${r[3]}-${r[4]}</td><td>${r[5]}</td><td>${r[6]}</td><td>${r[7]}</td><td>${r[8]}</td><td>${r[9]}</td><td>${r[10]=='True'?'✓':'✗'}</td></tr>`).join('');
</script></body></html>"""

if __name__ == "__main__":
    main()
