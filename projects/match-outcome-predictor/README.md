<div align="center">

**SOHAM DHURI · FOOTBALL DATA ANALYSIS**

# Premier League Match Outcome Predictor

### Home / Draw / Away probabilities from pre-match form and Elo — honestly evaluated

![Python](https://img.shields.io/badge/Python-0B1220?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-0B1220?style=flat-square&logo=scikitlearn&logoColor=white) ![data: football-data.co.uk](https://img.shields.io/badge/data-football-data.co.uk-0B1220?style=flat-square&labelColor=1E293B)

[← Portfolio](../../) · [Dashboard](predictor_dashboard.html) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>

---

Python + Machine Learning model that predicts Premier League match outcomes
(Home win / Draw / Away win) as probabilities, using only information available
before kick-off.

> Not betting advice. Football is inherently unpredictable; probabilities are estimates.

## Question
How well can pre-match team form and strength ratings predict Premier League
results — and can a machine-learning model beat simple baselines?

## Data
- **Source:** football-data.co.uk Premier League (E0) CSVs, fetched live
  **27 Dec 2026, 14:42 IST**
  (e.g. https://www.football-data.co.uk/mmz4281/2526/E0.csv — full URL list in `metrics.json`)
- **3,200 matches:** 2018-19 to 2025-26 complete seasons (380 each) +
  2026-27 partial season (160 matches at fetch time)
- 2018-19 is a warm-up season for Elo/form history; the 2026-27 partial season
  only refreshes current team ratings for `predict.py`

## Features (pre-match only — no leakage)
Features for each match are computed **before** that match is added to team
history, in strict chronological order:
- **Elo ratings** (start 1500, K=20, goal-difference multiplier, +60 home advantage), updated chronologically
- **Rolling last-5 form:** points, goals for/against, goal difference, shots, shots on target (differences between teams)
- **Home/away splits:** home team's home form, away team's away form
- **Rest days** difference (capped at 21)

## Split & models
Chronological split (no shuffling — the future is never used to predict the past):
- **Train:** 2019-20 to 2024-25 (2,280 matches)
- **Test:** 2025-26 (380 matches; actual results 42.6% Home, 27.4% Draw, 30.0% Away)

Models compared: Logistic Regression, Random Forest, Gradient Boosting,
plus two baselines (always predict Home; Elo-only logistic regression).

## Results (2025-26 test season)
| Model | Accuracy | Log loss | Brier |
|---|---|---|---|
| **Logistic Regression (deployed)** | **47.4%** | **1.0328** | **0.6219** |
| Random Forest | 48.4% | 1.0385 | 0.6264 |
| Gradient Boosting | 44.7% | 1.0950 | 0.6581 |
| Baseline: always Home | 42.6% | — | 1.1474 |
| Baseline: Elo-only logistic | 47.6% | 1.0262 | 0.6178 |

Honest findings:
- All ML models beat always-Home (42.6%), but the simple **Elo-only baseline
  had the best log loss (1.0262)** — extra form features added little beyond
  team strength. Reporting this matters more than hiding it.
- **Draws are the hard part:** Logistic Regression and Random Forest never
  predicted a draw as the most likely outcome (confusion matrix in
  `metrics.json`), even though 27.4% of test matches were draws. Their draw
  *probabilities* are still informative.
- Random Forest feature importance: `elo_diff` 0.225, `elo_home` 0.140,
  `elo_away` 0.090, then shots difference 0.086.
- Calibration (home-win probability): reasonably close in low bins
  (predicted 0.154 vs actual 0.129; 0.315 vs 0.347) but over-confident in the
  middle (0.503 predicted vs 0.415 actual).

## Sample predictions (ratings as of 27 Dec 2026)
```
$ python predict.py "Arsenal" "Chelsea"
  Arsenal win : 71.3%   Draw: 17.6%   Chelsea win: 11.1%
  Elo: Arsenal 1808.9 vs Chelsea 1583.1
  Expected goals (simple Poisson): 2.20 - 1.20
  Most likely scorelines: 2-1 (9.7%), 1-1 (8.8%), 2-0 (8.1%)

$ python predict.py "Man City" "Liverpool"
  Man City win: 59.2%   Draw: 22.9%   Liverpool win: 17.9%
```

## What-if explorer, explainability & confidence

`whatif.py` is pure logic (no model/file access) shared by the CLI and
mirrored by the dashboard JavaScript, so both agree exactly:

- **Scenario adjustments:** home advantage in Elo points (60 = model
  default, 0 = neutral venue), a home Elo shift (±200, e.g. a weakened
  favourite), home form shift (±1 pt/game, clamped to a perfect record)
  and home attack shift (±1 goal/game). Poisson scoreline inputs move
  consistently with the scenario, so the two views cannot contradict.
- **Explainability:** top factors are the exact logistic home-vs-away
  log-odds decomposition (coefficient gap × standardised feature),
  labelled in plain English with which team each factor favours.
- **Confidence & risk:** a deliberately conservative band (low /
  moderate / high / very high), favourite margin, normalised entropy,
  and risk flags (coin-flip, draw risk vs the 27.4% base rate, upset
  risk, over-confidence caution at 75%+).
- **Calibration check:** the observed home-win rate for the test-season
  bin containing the headline probability (no extrapolation beyond the
  observed bins).

```bash
python predict.py "Arsenal" "Chelsea" --home-advantage 0   # neutral venue
python predict.py "Arsenal" "Chelsea" --elo-shift -80 --form-shift 0.5
```

The dashboard's **What-if** section (nav-linked, next to the fixture
picker) exposes the same adjustments as labelled sliders with live
probabilities, delta vs no adjustment, confidence/risk, most-likely
scorelines, calibration note and top factors — with a reset button and
a clear error state if the same team is picked twice.

## Design & UX

The [standalone dashboard](predictor_dashboard.html) uses the portfolio's
dark premium language with a Premier League twist: deep-navy surface
(`#0F1226`), indigo cards (`#1A1E3D`), and the league's purple-to-green
gradient (`#37003C` → `#00FF85`) as the single accent. Typography is the
native system stack for instant offline rendering. Interactivity is
matchup-first: team selectors drive the Home/Draw/Away probability view,
backed by model-comparison and calibration tables — one file, no server.

```mermaid
flowchart LR
    A[3,200 PL matches] --> B[Elo + rolling form, pre-match only]
    B --> C[Chronological train/test split]
    C --> D[Logistic / RF / Gradient Boosting]
    D --> E[Log loss vs baselines]
    E --> F[predict.py + dashboard]
```

## How to run
```bash
pip install -r requirements.txt
python train_predictor.py        # fetch data, engineer features, train, evaluate,
                                 # save model.pkl + metrics.json + dashboard
python predict.py "Arsenal" "Chelsea"
python -m pytest tests -q   # 47 tests: logic, what-if, CLI, dashboard panel
```
Team names follow football-data.co.uk (e.g. `Man City`, `Man United`,
`Tottenham`, `Nott'm Forest`). Open `predictor_dashboard.html` in a browser
for the interactive fixture picker (uses embedded ratings + logistic
coefficients, clearly labelled as an approximation), model comparison,
feature importance and all 380 test-season predictions.

## Files
- `train_predictor.py` — reproducible pipeline (fetch → features → train → evaluate → dashboard)
- `predict.py` — CLI predictor with Poisson scorelines, confidence/risk,
  calibration check, top factors and `--home-advantage/--elo-shift/
  --form-shift/--attack-shift` what-if flags
- `whatif.py` — pure what-if / explainability / confidence logic
- `whatif_panel.html` — dashboard what-if panel fragment (inlined into
  `predictor_dashboard.html` at build time by `train_predictor.py`)
- `model.pkl` — trained model + current team Elo/form state (generated by
  `train_predictor.py`, not committed — run training before `predict.py`)
- `metrics.json` — sources, split, all metrics, confusion matrices, calibration
- `matches_clean.csv` — 3,200 cleaned matches
- `features_sample.csv`, `test_predictions.csv` — feature/prediction samples
- `predictor_dashboard.html` — standalone dashboard (no dependencies)

## Limitations
No line-ups, injuries, suspensions, transfers, manager changes or xG data.
Promoted teams start from league-average form defaults. Elo parameters are
hand-chosen, not tuned. One test season (380 matches) means metrics have
meaningful uncertainty.

## Next steps
Add xG-based features (e.g. Understat/FBref), tune Elo K/home advantage by
backtesting, try Dixon-Coles Poisson regression, add squad availability data,
and extend to other leagues (La Liga, Bundesliga) for more training data.

## LinkedIn blurb (honest, ready to post)
> Built my second football data project ⚽🤖 — a Premier League match outcome
> predictor in Python. Trained Logistic Regression, Random Forest and Gradient
> Boosting on 2,280 matches (2019–2025) using pre-match Elo ratings and
> rolling form, then tested on the full 2025-26 season: 47–48% accuracy vs
> 42.6% for always predicting a home win. Most interesting finding: a simple
> Elo-only baseline beat the bigger models on log loss, and draws remain the
> hardest outcome to predict. Full code, metrics and dashboard in the repo.
> #FootballAnalytics #MachineLearning #Python #DataScience #PremierLeague

---

<div align="center">

Part of the **Soham Dhuri** portfolio · [All projects](../../) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>
