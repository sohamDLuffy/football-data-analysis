<div align="center">

# ⚽ Football Data Analysis

### Turning a love of football and FPL into reproducible data projects

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-00758F?style=flat-square)
![Power BI](https://img.shields.io/badge/Power%20BI-F2C811?style=flat-square&logo=powerbi&logoColor=black)

By **Soham Dhuri** · Thane, India · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b) · [GitHub profile](https://github.com/sohamDLuffy)

</div>

I love football as a sport and I'm an active Fantasy Premier League (FPL) player. This repository is my football analytics portfolio: real public data, reproducible Python pipelines, honest model evaluation, and a standalone dashboard per project. No invented statistics — every number below can be re-derived by running the code.

---

## 📊 Projects

| Project | Question it answers | Data | Headline result | Complexity / skills |
|---|---|---|---|---|
| [xG Shot Quality Model](projects/xg-shot-quality-model/) | How likely is a shot to become a goal, from pre-shot context alone? | StatsBomb Open Data, Premier League 2015/16, 9,908 shots | Random Forest log loss 0.288, Logistic AUC 0.788; benchmarked vs StatsBomb xG (AUC 0.796) | Event-data pipeline, freeze-frame features, calibration, GroupKFold OOF, leakage tests |
| [Player Similarity & Scouting Engine](projects/player-similarity-scouting-engine/) | Which players are statistically similar, and what archetypes exist? | Official FPL API GW17, 293 players ≥450 mins | 6 archetypes via PCA+KMeans; Haaland→Mateta cosine 0.967 | Percentiles, scaling, PCA, clustering, cosine NN, radar CLI |
| [FPL Squad Optimiser](projects/fpl-squad-optimiser/) | What is the provably optimal £100m FPL squad under all rules? | Official FPL API + fixtures, GW18–21 horizon | ILP optimum 271.38 xPts objective, +1.19 vs greedy, £99.8m | Integer programming (PuLP/CBC), expected-points model, sensitivity analysis |
| [Match Outcome Predictor](projects/match-outcome-predictor/) | Can pre-match team data predict Home / Draw / Away outcomes? | 3,200 Premier League matches, football-data.co.uk | Logistic Regression: 47.4% test accuracy, log loss 1.033 vs 42.6% always-home | Elo, rolling form, chronological split, probabilistic evaluation |
| [FPL Player Value Analysis](projects/fpl-player-value/) | Which Premier League players offer the best value and attacking threat per 90? | Official FPL API snapshot, GW17, 689 players | De Cuyper best value at 19.83 pts/£m; Haaland most points but 160th of 293 on value | API pipeline, per-90 metrics, value modelling, dashboard |

Each project folder contains its own README with methodology, metric definitions, limitations and run instructions, plus clean CSVs and a standalone HTML dashboard.

## 🛠️ Skills demonstrated

- **Python** — API fetching, data cleaning, feature engineering, reproducible scripts
- **Machine learning** — scikit-learn + XGBoost (Logistic Regression, Random Forest, Gradient Boosting), PCA/KMeans clustering, cosine similarity, chronological/grouped splits, leakage control, calibration, log loss / Brier / ROC-AUC evaluation
- **Optimisation** — integer linear programming (PuLP/CBC) with hard constraints, greedy baselines and sensitivity analysis
- **Software engineering** — modular `src/` packages, unit tests (geometry, percentiles, constraints), CLI tools, reproducible pipelines
- **Football analytics** — expected goals involvement (xGI/90), Elo ratings, rolling form, value-for-money modelling
- **Data tools** — SQL, Power BI, Excel, CSV/JSON pipelines

## 📂 Repository structure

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

## ▶️ How to run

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

## 🔍 Honesty notes

- All statistics come from the public sources named in each project README; fetch dates are recorded there.
- Model metrics are reported exactly as measured on a held-out test season, including where a simpler baseline (Elo-only) beat the ML models on log loss.
- Draws are the hardest outcome to predict; the models' failure to call them is documented, not hidden.
- The predictor is an analytics portfolio project, not betting advice.

## 👤 About

Soham Dhuri — B.Tech Computer Engineering (2025), Thane, Maharashtra. Software developer / data analyst building toward a career in football data analysis, in parallel with an active job search. Immediate joiner, open to Data Analyst, Software Developer and Football Data Analyst roles in Mumbai / Thane / Navi Mumbai or remote (India).
