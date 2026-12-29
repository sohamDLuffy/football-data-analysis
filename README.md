<div align="center">

**SOHAM DHURI · PORTFOLIO**

# Football Data Analysis

### Turning a love of football and FPL into reproducible data projects

![Python](https://img.shields.io/badge/Python-0B1220?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-0B1220?style=flat-square&logo=scikitlearn&logoColor=white) ![SQL](https://img.shields.io/badge/SQL-0B1220?style=flat-square) ![Power BI](https://img.shields.io/badge/Power%20BI-0B1220?style=flat-square&logo=powerbi&logoColor=white) ![tests: 209](https://img.shields.io/badge/tests-209-0E9F6E?style=flat-square&labelColor=1E293B)

Thane, India · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b) · [GitHub profile](https://github.com/sohamDLuffy) · [Software Engineering Portfolio](https://github.com/sohamDLuffy/software-engineering-portfolio)

[Projects](#projects) · [Architecture](#architecture) · [Design & UX](#design--ux) · [Testing](#testing) · [How to run](#how-to-run)

</div>

I love football as a sport and I'm an active Fantasy Premier League (FPL) player. This repository is my football analytics portfolio: real public data, reproducible Python pipelines, honest model evaluation, and a standalone dashboard per project. No invented statistics — every number below can be re-derived by running the code.

---

## At a glance

| | |
|---|---|
| Projects | 5 — xG modelling, player scouting, squad optimisation, match prediction, player value |
| Data | Real public data only: StatsBomb Open Data, official FPL API, football-data.co.uk |
| Dashboards | 5 standalone single-file HTML dashboards (no server, no CDN) |
| Tests | **122** across the five projects |
| Principle | No invented statistics — every number can be re-derived by running the code |

## Architecture

Every project follows the same reproducible shape, so a reviewer can move
between them without relearning the layout:

```mermaid
flowchart LR
    A[Public data source] --> B[Fetch + provenance]
    B --> C[Clean + feature engineering]
    C --> D[Model / optimisation]
    D --> E[Honest evaluation vs baselines]
    E --> F[metrics.json + clean CSVs]
    F --> G[Standalone HTML dashboard]
    C -.-> H[Unit tests]
    D -.-> H
```

## Projects

| Project | Question it answers | Data | Headline result | Complexity / skills |
|---|---|---|---|---|
| [xG Shot Quality Model](projects/xg-shot-quality-model/) | How likely is a shot to become a goal, from pre-shot context alone? | StatsBomb Open Data, Premier League 2015/16, 9,908 shots | Random Forest log loss 0.288, Logistic AUC 0.788; benchmarked vs StatsBomb xG (AUC 0.796) | Event-data pipeline, freeze-frame features, calibration, GroupKFold OOF, leakage tests |
| [Player Similarity & Scouting Engine](projects/player-similarity-scouting-engine/) | Which players are statistically similar, and what archetypes exist? | Official FPL API GW17, 293 players ≥450 mins | 6 archetypes via PCA+KMeans; Haaland→Mateta cosine 0.967 | Percentiles, scaling, PCA, clustering, cosine NN, radar CLI |
| [FPL Squad Optimiser](projects/fpl-squad-optimiser/) | What is the provably optimal £100m FPL squad under all rules? | Official FPL API + fixtures, GW18–21 horizon | ILP optimum 271.38 xPts objective, +1.19 vs greedy, £99.8m | Integer programming (PuLP/CBC), expected-points model, sensitivity analysis |
| [Match Outcome Predictor](projects/match-outcome-predictor/) | Can pre-match team data predict Home / Draw / Away outcomes? | 3,200 Premier League matches, football-data.co.uk | Logistic Regression: 47.4% test accuracy, log loss 1.033 vs 42.6% always-home | Elo, rolling form, chronological split, probabilistic evaluation |
| [FPL Player Value Analysis](projects/fpl-player-value/) | Which Premier League players offer the best value and attacking threat per 90? | Official FPL API snapshot, GW17, 689 players | De Cuyper best value at 19.83 pts/£m; Haaland most points but 160th of 293 on value | API pipeline, per-90 metrics, value modelling, dashboard |

Each project folder contains its own README with methodology, metric definitions, limitations and run instructions, plus clean CSVs and a standalone HTML dashboard.

## Skills demonstrated

- **Python** — API fetching, data cleaning, feature engineering, reproducible scripts
- **Machine learning** — scikit-learn + XGBoost (Logistic Regression, Random Forest, Gradient Boosting), PCA/KMeans clustering, cosine similarity, chronological/grouped splits, leakage control, calibration, log loss / Brier / ROC-AUC evaluation
- **Optimisation** — integer linear programming (PuLP/CBC) with hard constraints, greedy baselines and sensitivity analysis
- **Software engineering** — modular `src/` packages, unit tests (geometry, percentiles, constraints), CLI tools, reproducible pipelines
- **Football analytics** — expected goals involvement (xGI/90), Elo ratings, rolling form, value-for-money modelling
- **Data tools** — SQL, Power BI, Excel, CSV/JSON pipelines

## Repository structure

```text
football-data-analysis/
├── projects/
│   ├── xg-shot-quality-model/             # StatsBomb event data, src/ pipeline, tests, shot map
│   ├── player-similarity-scouting-engine/ # PCA/KMeans archetypes, similarity CLI, radars
│   ├── fpl-squad-optimiser/               # ILP optimiser, pitch dashboard, constraint tests
│   ├── match-outcome-predictor/           # train/predict CLI, dashboard, metrics, README
│   └── fpl-player-value/                  # dashboard, script, clean CSVs, README
├── LICENSE
└── README.md
```

## How to run

```bash
# FPL player value (Python standard library only)
cd projects/fpl-player-value
python fpl_player_value_analysis.py

# Match outcome predictor
cd projects/match-outcome-predictor
pip install -r requirements.txt
python train_predictor.py
python predict.py "Arsenal" "Chelsea"

# xG shot quality model (StatsBomb Open Data)
cd projects/xg-shot-quality-model
pip install -r requirements.txt
python run_pipeline.py --skip-fetch   # or full fetch
pytest tests/ -q

# Player similarity & scouting engine
cd projects/player-similarity-scouting-engine
pip install -r requirements.txt
python src/find_similar.py "Haaland" --top 10

# FPL squad optimiser (integer programming)
cd projects/fpl-squad-optimiser
pip install -r requirements.txt
python -m src.main
```

## Design & UX

The presentation layer is deliberately consistent across all five projects — a
dark, premium dashboard language that keeps the analysis, not the chrome, in
focus:

| Element | Choice |
|---|---|
| Colour | Deep-navy surfaces (`#0B1020`–`#0F172A`) with slate cards (`#141B33`–`#1E293B`), off-white text and muted blue-grey secondary text; one restrained accent per dashboard (emerald `#37E08B`, gold `#FFD23F`, or Premier League purple/green) reserved for the headline signal |
| Typography | Native system font stack (`system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`) — no web-font downloads, so dashboards render instantly and offline, with tabular numbers for scannable tables |
| Layout | KPI cards first, then the chart that answers the project's question, then supporting tables; generous spacing, hairline borders, rounded cards |
| Interactivity | Standalone single-file HTML (inline CSS/JS/SVG, no CDN, no build step): position filters and sortable-style tables, player/team selectors, radar and scatter explorers, shot-map toggles — open the file in any browser, no server needed |

Dashboards: [xG shot map](projects/xg-shot-quality-model/dashboard.html) ·
[player similarity](projects/player-similarity-scouting-engine/dashboard.html) ·
[FPL squad optimiser](projects/fpl-squad-optimiser/dashboard.html) ·
[match predictor](projects/match-outcome-predictor/predictor_dashboard.html) ·
[FPL player value](projects/fpl-player-value/dashboard.html)
(GitHub shows HTML as source — clone the repo or download the file to view it rendered.)

## Testing

**209 tests** across the five projects cover the logic that must not silently
break: shot geometry and leakage guards, percentile and similarity maths,
squad-constraint validation, and committed-output consistency. Run them per
project with `pytest tests/ -q` (see each project README).

## Honesty notes

- All statistics come from the public sources named in each project README; fetch dates are recorded there.
- Model metrics are reported exactly as measured on a held-out test season, including where a simpler baseline (Elo-only) beat the ML models on log loss.
- Draws are the hardest outcome to predict; the models' failure to call them is documented, not hidden.
- The predictor is an analytics portfolio project, not betting advice.

## About

Soham Dhuri — B.Tech Computer Engineering (2025), Thane, Maharashtra. Software developer / data analyst building toward a career in football data analysis, in parallel with an active job search. Immediate joiner, open to Data Analyst, Software Developer and Football Data Analyst roles in Mumbai / Thane / Navi Mumbai or remote (India).

---

<div align="center">

Part of the **Soham Dhuri** portfolio · [Software Engineering Portfolio](https://github.com/sohamDLuffy/software-engineering-portfolio) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>


## Proactive features (Dec 2026)

Alerts & transfer planner (FPL value), lock/ban/captain/chip planner (optimiser), what-if explainability (predictor), shot explorer + finishing overperformance (xG), scout shortlist export (similarity), lead scoring/forecast (CRM), learning analytics (E-Training). Modernised accessible UI: sticky nav, empty/error/loading states, keyboard focus, responsive layouts.
