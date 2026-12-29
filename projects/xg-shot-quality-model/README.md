<div align="center">

**SOHAM DHURI · FOOTBALL DATA ANALYSIS**

# xG Shot Quality Model

### How likely is a shot to become a goal — from pre-shot context alone?

![Python](https://img.shields.io/badge/Python-0B1220?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-0B1220?style=flat-square&logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-0B1220?style=flat-square) ![data: StatsBomb Open Data](https://img.shields.io/badge/data-StatsBomb%20Open%20Data-0B1220?style=flat-square&labelColor=1E293B)

[← Portfolio](../../) · [Dashboard](dashboard.html) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>

---

An expected-goals (xG) model that estimates the probability a shot becomes a
goal from information available *before* the shot is struck: location
geometry, body part, technique, assist context and freeze-frame defensive
positioning. Trained and honestly evaluated on a full Premier League season
of StatsBomb event data, and benchmarked against StatsBomb's own xG.

> Not betting advice. xG is a shot-quality estimate, not a prediction that a
> specific shot will or won't go in.

## Question

How well can pre-shot information predict whether a shot becomes a goal —
and how close can a transparent, reproducible model get to StatsBomb's
proprietary xG on the same shots?

## Data (real data only)

- **Source:** [StatsBomb Open Data](https://github.com/statsbomb/open-data),
  fetched from raw GitHub URLs on **2026-12-27 15:20 IST**
  (`data/competitions.json`, `data/matches/2/27.json`,
  `data/events/{match_id}.json` for all 380 matches).
- **Competition/season:** Premier League 2015/2016
  (competition_id 2, season_id 27) — the Leicester City title season.
- **9,908 shots, 988 goals (9.97% conversion)**, 2015-08-08 to 2016-05-17,
  including 91 penalties (74 scored), 1,608 headers and 464 one-on-ones.
- Raw event files (~3 MB per match) are parsed in memory and discarded;
  the committed artefact is `data/shots_clean.csv` (full season, 3.8 MB)
  with one row per shot plus an out-of-fold xG column (`oof_xg`).
- Data provided by StatsBomb. Please credit StatsBomb if you reuse it.

## Architecture

```text
run_pipeline.py            # end-to-end entry point
src/
  data_pipeline.py         # fetch matches/events, extract Shot events,
                           # link key passes, freeze-frame context
  features.py              # shot geometry (distance/angle), feature lists,
                           # leakage guard (FORBIDDEN_FEATURES)
  train.py                 # chronological match-grouped split, 5 models,
                           # out-of-fold predictions for season totals
  evaluate.py              # ROC-AUC / log loss / Brier / ECE, calibration
                           # table, player & team goals-vs-xG tables
  build_dashboard.py       # standalone dashboard.html (no external assets)
  insights.py              # pure shot filters, chance tiers, finishing, insights
  dashboard_panel.html     # shot-explorer panel fragment (inlined at build)
tests/                     # 49 geometry / leakage / split / calibration / insights tests
data/shots_clean.csv       # 9,908 shots + engineered features + oof_xg
data/test_predictions.csv  # held-out test shots with best-model xG
metrics.json               # every number in this README, machine-readable
dashboard.html             # shot map, calibration, model & player/team tables
```

## Methodology

### Features (pre-shot only — no leakage)

StatsBomb coordinates are 120 × 80, attacking left-to-right, goal centred at
(120, 40), posts approximated at (120, 36) and (120, 44).

- **Geometry:** `x`, `y`, distance to goal, log-distance, shot angle
  (angle subtended by the posts), dx to goal, |y − 40|, inside-box flag.
  Distance is the dominant signal: shots within 6 units of goal converted
  at 36.7%, shots beyond 25 units at 2.6%.
- **Shot context:** body part (Right Foot / Left Foot / Head / Other),
  technique (Normal, Volley, Half Volley, Lob, Overhead Kick, Diving
  Header, Backheel), shot type (Open Play / Free Kick / Penalty / Corner),
  play pattern, first-time, aerial-won, under-pressure, is-header,
  is-penalty.
- **Big chances:** StatsBomb has no explicit "big chance" label; its
  `one_on_one` flag (464 shots, 26.5% conversion) is used as the closest
  pre-shot proxy and named as such.
- **Assist context** (from the linked key pass, present for 7,175 shots):
  assist type (Regular Play / Corner / Free Kick / Throw-in / Recovery / …),
  pass height, assist location, and a cutback proxy (assist from the byline
  zone, x ≥ 114, deeper than the shot; 1,145 shots).
- **Freeze-frame defensive context:** defenders inside the shooter–goal
  triangle, nearest-opponent distance, goalkeeper distance to shooter and
  to goal, opponents in the box. All describe the moment of the shot.
- **Excluded as leakage:** shot outcome, end location, related-event
  outcomes, and **StatsBomb's own xG** — the last is kept only as an
  external benchmark, never a feature. A unit test enforces this.

### Split & models

Chronological, match-grouped split (no match in both sets, test strictly in
the future, boundary aligned to a whole date):

- **Train:** 303 matches, 7,829 shots, 2015-08-08 → 2016-03-20
- **Test:** 77 matches, 2,079 shots, 2016-04-02 → 2016-05-17
  (228 goals, 10.97% conversion — a higher-scoring run-in than the
  training period, which makes calibration genuinely harder)

Models compared, all with median/mode imputation + one-hot encoding
(numeric scaling for Logistic Regression): constant baseline (train goal
rate), Logistic Regression, Random Forest (500 trees), Hist Gradient
Boosting, and XGBoost. Hyperparameters are sensible defaults chosen before
seeing test results — the test set was not used for tuning.

For full-season player/team totals, **out-of-fold (OOF) predictions** are
generated with 5-fold GroupKFold by match using the best model type, so
every shot's xG comes from a model that never trained on its match.

### Metrics

ROC-AUC (ranking), log loss and Brier score (probability quality), and
expected calibration error (ECE, from 10 equal-count calibration bins).
Accuracy at 0.5 is recorded in `metrics.json` but is a poor xG headline —
most shots are correctly "predicted" as non-goals by any model.

## Results (chronological test set, 2,079 shots)

| Model | ROC-AUC | Log loss | Brier | ECE | AUC (non-pen) | Log loss (non-pen) |
|---|---|---|---|---|---|---|
| Baseline (train goal rate) | 0.5000 | 0.3467 | 0.0978 | 0.0158 | 0.5000 | 0.3310 |
| Logistic Regression | 0.7879 | 0.2893 | 0.0825 | 0.0133 | 0.7735 | 0.2817 |
| **Random Forest (best log loss)** | **0.7726** | **0.2881** | **0.0821** | **0.0132** | **0.7566** | **0.2883** |
| Hist Gradient Boosting | 0.7587 | 0.3116 | 0.0844 | 0.0349 | 0.7411 | 0.3127 |
| XGBoost | 0.7677 | 0.2911 | 0.0812 | 0.0239 | 0.7509 | 0.2920 |
| StatsBomb xG (benchmark, not a feature) | 0.7963 | 0.2789 | 0.0792 | 0.0167 | 0.7825 | 0.2755 |

Honest findings:

- **Random Forest wins on log loss (0.2881) and calibration (ECE 0.0132),
  but Logistic Regression ranks shots better (AUC 0.7879 vs 0.7726)** and
  is the best of my models on non-penalty shots. Which model is "best"
  depends on whether you care about ranking or probability quality — for
  xG totals, calibration matters more, hence Random Forest for OOF totals.
- **StatsBomb's xG still beats every model here** (log loss 0.2789,
  AUC 0.7963). That gap is expected: their model is trained on far more
  data across competitions. Closing most of the gap to a professional
  benchmark with one season of open data is the result; claiming to beat
  it would not be credible. OOF xG correlates 0.877 with StatsBomb xG.
- Gradient boosting (both implementations) under-performed the simpler
  models on this test window — with ~7.8k training shots and a
  higher-scoring test period, the boosters were over-confident
  (Hist GB mean predicted xG 0.088 vs 0.110 observed).
- Calibration (Random Forest): the highest-xG decile averaged 0.418
  predicted vs 0.389 observed; the lowest decile 0.009 vs 0.024 — a
  slight under-prediction of long shots. Full decile table in
  `metrics.json` and plotted in `dashboard.html`.
- Top Random Forest features: GK distance to shooter (0.093), shot angle
  (0.087), distance / log-distance (0.078 each), GK distance to goal
  (0.068), nearest opponent (0.059). Freeze-frame context earns its place
  alongside classic geometry.
- Out-of-fold over the full season: AUC 0.7877, log loss 0.2641,
  Brier 0.0738, ECE 0.0081; total OOF xG 1,006.9 vs 988 actual goals
  (StatsBomb total: 971.4).

### Player & team over/under-performance (OOF xG, full season)

- **Sergio Agüero** over-performed most among players with 50+ shots:
  24 goals from 17.8 xG (**+6.2**), ahead of Anthony Martial (+4.8) and
  Riyad Mahrez (+4.2). **Aleksandar Mitrović** under-performed most:
  9 goals from 13.0 xG (**−4.0**).
- **Manchester City** scored most above expectation as a team
  (71 goals, 62.7 xG, **+8.3**); **Watford** furthest below
  (36 goals, 45.4 xG, **−9.4**).
- **Leicester City's title was built on chance quality, not finishing
  luck:** the league's highest xG per shot (0.132) and highest total xG
  (69.3), scoring 67 — slightly *below* expectation. Their counter-attacking
  created fewer, better chances than anyone else.
- Goals − xG over one season mixes finishing skill, goalkeeping faced and
  variance. It is a descriptive lens, not a pure finishing-skill ranking.

## Dashboard

Open `dashboard.html` in any browser (standalone, works offline):
filterable shot map of all attacking-half shots sized by OOF xG,
calibration curve for the best model, model comparison table, and
player/team goals-vs-xG tables.

The **Shot explorer** section (nav-linked, under the shot map) slices
all 9,908 shots by body part, situation (open play / penalty / free
kick / from corner / counter-attack / throw-in), chance-quality xG
band and outcome. One filter drives everything consistently: the shot
map redraws with the subset, alongside summary stats (shots, goals,
xG, goals−xG, xG/shot, conversion, big chances), a chance-tier table
(big ≥0.35, good 0.15–0.35, half 0.07–0.15, low 0.03–0.07,
speculative <0.03), a finishing over/under-performance table
(goals−xG, min. 30 shots in-filter so cameos cannot top it), and
plain-English insights computed from the current slice. Empty filter
combinations show an explicit empty state with a reset, never a blank
chart. For scale: big chances were only 466 of 9,908 shots but
produced 246 of 988 goals. The logic lives in `src/insights.py` as
pure functions and is mirrored exactly by the dashboard JavaScript.

## Design & UX

The [standalone dashboard](dashboard.html) uses the portfolio's dark premium
language: deep-navy surface (`#0F172A`), slate cards (`#1E293B`), off-white
text, and a single accent for goals versus non-goals on the shot map.
Typography is the native system stack (`system-ui, -apple-system, "Segoe UI",
Roboto`) so it renders instantly offline. Interactivity is built in, not
bolted on: shot-map view toggles, calibration and model-comparison tables,
and player/team goals-vs-xG views — all in one file, no CDN or server.

```mermaid
flowchart LR
    A[StatsBomb events] --> B[Shot extraction + freeze frames]
    B --> C[Geometry + context features]
    C --> D[Grouped chronological split]
    D --> E[5 models vs StatsBomb xG]
    E --> F[metrics.json + dashboard.html]
```

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py               # fetch 380 matches, train, evaluate,
                                     # write CSVs, metrics.json, dashboard
python run_pipeline.py --skip-fetch  # reuse data/shots_clean.csv (~90 s)
python run_pipeline.py --limit-matches 20   # smoke test
python -m pytest tests/ -q           # 49 tests incl. filters/tiers/finishing/insights
```

The full run downloads ~1.1 GB of event JSON in parallel and took
~9 minutes end-to-end; only shot rows are kept. XGBoost is optional — the pipeline
skips it cleanly if not installed.

## Limitations & next steps

- **One season, one league.** 9,908 shots is small for gradient boosting;
  pooling StatsBomb's other open competitions/seasons (with
  competition/season effects) is the obvious next step and would likely
  close more of the gap to StatsBomb xG.
- **No shooter identity** by design (xG measures chance quality, not
  finishing skill) and no goalkeeper identity/positioning beyond distance.
- Freeze-frame features are simple summaries (counts/distances), not the
  full spatial model StatsBomb uses; defender/GK angles and occlusion of
  the goal mouth could add signal.
- Penalties are included with a flag rather than modelled separately;
  non-penalty metrics are reported alongside throughout.
- The chronological test window (April–May) had a higher goal rate than
  training, so test calibration is pessimistic relative to a random split —
  deliberately so, as that is the deployment-realistic setting.

## About

Soham Dhuri — B.Tech Computer Engineering (2025), Thane, Maharashtra.
Building toward a career in football data analysis; open to Data Analyst /
Football Data Analyst roles in Mumbai / Thane / Navi Mumbai or remote
(India). Data provided by StatsBomb.

---

<div align="center">

Part of the **Soham Dhuri** portfolio · [All projects](../../) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>
