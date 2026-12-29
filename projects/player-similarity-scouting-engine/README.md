<div align="center">

**SOHAM DHURI · FOOTBALL DATA ANALYSIS**

# Player Similarity & Scouting Engine

### Who plays like whom — and what archetypes exist in the Premier League?

![Python](https://img.shields.io/badge/Python-0B1220?style=flat-square&logo=python&logoColor=white) ![PCA + KMeans](https://img.shields.io/badge/PCA%20+%20KMeans-0B1220?style=flat-square) ![data: Official FPL API](https://img.shields.io/badge/data-Official%20FPL%20API-0B1220?style=flat-square&labelColor=1E293B)

[← Portfolio](../../) · [Dashboard](dashboard.html) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>

---

Who plays like whom? What player archetypes exist in the Premier League right
now, and where are the cheaper lookalikes? This project builds per-90 player
profiles from the official FPL API, clusters them into archetypes
(PCA + KMeans), and answers "find me players like X" with position-filtered
cosine similarity — via a CLI and a standalone dashboard.

> Similarity measures profile *shape*, not quality or future performance.
> Not betting advice.

## Snapshot (real data, live fetch)

- **Source:** official Fantasy Premier League API, `bootstrap-static`
  (https://fantasy.premierleague.com/api/bootstrap-static/)
- **Fetched:** 2026-12-27 15:22:55 IST · **Gameweek 17** was the current gameweek
  (in progress at fetch; next: Gameweek 18)
- **Payload:** 689 players, 20 teams
- **Pool:** 293 players with **≥ 450 minutes**
  (MID 138, DEF 106, FWD 28, GKP 21). The threshold is ~5 full matches: below it, per-90 rates are
  noise (one goal in a 60-minute cameo = 1.5 goals/90). It keeps regulars and
  rotation players a scout would actually compare, at the cost of excluding
  small-sample breakouts — raise/lower it with `--min-minutes` in `build.py`.

## Architecture

```
src/
  fetch_data.py   official FPL API fetch + snapshot provenance (IST, gameweek)
  features.py     per-90 engineering, position percentiles, radar axes
  model.py        winsorise + StandardScaler, PCA, KMeans k-selection, archetype naming
  similarity.py   name lookup (accent-insensitive), cosine nearest neighbours
  scouting.py     pure role-fit, value filters, comparison, shortlist + export
  dashboard_panel.html  scout-shortlist panel fragment (inlined at build)
  dashboard.py    standalone dashboard.html (SVG scatter + radar explorer)
  report.py       renders this README from metrics.json (numbers can't drift)
  build.py        end-to-end pipeline: fetch -> features -> model -> outputs
  find_similar.py CLI: python src/find_similar.py "Haaland" --top 10
tests/            unittest: percentiles, per-90, similarity, name matching
players_features.csv   one row per pooled player (features, percentiles, archetype, PC1/PC2)
metrics.json           provenance, k-selection table, PCA, archetypes, example queries
dashboard.html         standalone, no CDN — open it in a browser
```

## Features

Expanded per-90 set in the CSV: goals, assists, goal involvements, xG, xA,
xGI, xG/xA overperformance, threat, creativity, influence, ICT, BPS, bonus,
clean sheets, goals conceded, xGC, saves, penalties saved/missed, own goals,
yellow/red cards, clearances-blocks-interceptions, recoveries, tackles,
defensive contribution, points/90 — plus price, ownership, form, minutes
share and starts as context.

**Model features (17)** — the non-redundant subset used for
scaling/PCA/KMeans/similarity: `goals_per90`, `assists_per90`, `xg_per90`, `xa_per90`, `threat_per90`, `creativity_per90`, `influence_per90`, `bps_per90`, `bonus_per90`, `clean_sheets_per90`, `goals_conceded_per90`, `xgc_per90`, `saves_per90`, `cbi_per90`, `recoveries_per90`, `tackles_per90`, `yellow_cards_per90`.
Derived duplicates (ICT, xGI, defensive contribution) and market variables
(price, ownership, form) are excluded from the model so one trait is not
double-weighted and "similar" does not secretly mean "similarly priced".
Price is used afterwards, as a filter — that is the scouting question.

## Methodology

1. **Percentile profiles by position.** Every per-90 metric is ranked within
   GKP/DEF/MID/FWD (100 = best in position; goals conceded, xGC and cards
   inverted). A defender at the 90th percentile for goals is a different
   signal from a forward at the 90th. Radar axes (Finishing, Creation,
   Influence, Bonus, Defensive actions, Solidity, Availability, Output) are
   means of the relevant percentiles.
2. **Scaling.** Winsorise each model feature to its 1st–99th percentile, then
   `StandardScaler`. Without winsorising, Haaland's goals stretch one axis
   and every distance becomes "distance from Haaland".
3. **PCA** for visualisation and interpretation (neighbours use full space).
4. **KMeans archetypes**, k chosen by the elbow (knee of the normalised
   inertia curve) over k = 3–10, restricted to k ≥ 5, with silhouette
   reported for every k. Archetype names come from transparent rules on the
   centroid z-scores + position mix (`model.name_archetype`), so a refresh
   re-labels itself.
5. **Cosine similarity** in scaled space, **same position only** by default,
   with optional `--max-price` / `--min-minutes` neighbour filters.

## Results

### PCA

PC1 explains 33.1%, PC2 14.3% (together
47.4%); the first five PCs keep
78.7%.

- **PC1** (attacking output / BPS): threat_per90 (+0.36), bps_per90 (+0.35), bonus_per90 (+0.34), goals_per90 (+0.33), xg_per90 (+0.33)
- **PC2** (team defensive context): goals_conceded_per90 (+0.50), clean_sheets_per90 (-0.48), xgc_per90 (+0.44), influence_per90 (+0.30), goals_per90 (+0.25)
- **PC3**: saves_per90 (+0.55), tackles_per90 (-0.42), recoveries_per90 (+0.39), yellow_cards_per90 (-0.25), creativity_per90 (-0.21)

Honest read: PC2 being clean-sheets-vs-conceded means defender/GK profiles
carry a large dose of *team* context, not just individual skill. The
archetypes below show the same effect and are labelled accordingly.

### Choosing k

| k | Inertia | Silhouette | Knee distance | Cluster sizes |
|---|---|---|---|---|
| 3 | 3123 | 0.285 | 0.000 | 176, 96, 21 |
| 4 | 2750 | 0.192 | 0.109 | 100, 89, 83, 21 |
| 5 | 2460 | 0.201 | 0.171 | 104, 80, 52, 36, 21 |
| 6 **← chosen** | 2263 | 0.197 | 0.180 | 78, 55, 53, 50, 36, 21 |
| 7 | 2123 | 0.197 | 0.158 | 71, 55, 53, 49, 30, 21, 14 |
| 8 | 2013 | 0.183 | 0.119 | 62, 49, 48, 38, 31, 30, 21, 14 |
| 9 | 1931 | 0.172 | 0.064 | 51, 44, 43, 42, 31, 26, 21, 21, 14 |
| 10 | 1865 | 0.164 | 0.000 | 45, 42, 37, 34, 29, 27, 23, 21, 21, 14 |

Silhouette alone prefers k = 3 (0.285), which only separates goalkeepers / defenders / attackers — too coarse to scout with. The elbow (knee of the normalised inertia curve) falls at k = 6 among granular solutions (k >= 5), with silhouette 0.197, within 0.004 of the best granular alternative (k = 5, 0.201). k = 6 also separates pure centre-back anchors from clean-sheet regulars and creators from finishers, which smaller k merges. Chosen: k = 6.

### Archetypes (k = 6)

| Archetype | n | Position mix | Defining traits (centroid) | Exemplars (closest to centroid) | Mean price | Mean pts/90 |
|---|---|---|---|---|---|---|
| Creators / playmakers | 50 | MID 46, DEF 4 | xa, creativity, assists, bps | McGinn, Dewsbury-Hall, Clarke | £6.4m | 5.27 |
| Penalty-box finishers | 36 | FWD 24, MID 12 | xg, goals, threat, bonus | Havertz, Ndoye, Evanilson | £6.4m | 5.60 |
| Clean-sheet regulars (strong-team context) | 78 | MID 47, DEF 27, FWD 4 | clean_sheets, yellow_cards, tackles, recoveries | Armstrong, Tonali, Kerkez | £5.1m | 3.83 |
| Goalkeepers (shot-stoppers) | 21 | GKP 21 | saves, recoveries, influence, xgc | Pickford, Leno, Horníček | £4.9m | 3.46 |
| Defensive workers in leaky teams | 53 | MID 33, DEF 20 | goals_conceded, xgc, tackles, recoveries | Wharton, Kamada, Berge | £4.8m | 3.17 |
| Centre-back anchors | 55 | DEF 55 | cbi, influence, xgc, goals_conceded | Affengruber, Ajer, Virgil | £4.9m | 3.81 |

### Example similarity queries (same position only)

### Most similar to Haaland (MCI, FWD, £15.9m, 7.47 pts/90)

| # | Player | Team | Price | Similarity | Pts/90 | Minutes |
|---|---|---|---|---|---|---|
| 1 | Mateta | CRY | £6.3m | 0.967 | 6.99 | 489 |
| 2 | N.Jackson | AVL | £7.0m | 0.950 | 6.57 | 1261 |
| 3 | João Pedro | CHE | £7.6m | 0.892 | 7.87 | 549 |
| 4 | Calvert-Lewin | LEE | £6.5m | 0.869 | 5.17 | 1479 |
| 5 | Isak | LIV | £9.1m | 0.851 | 5.32 | 1319 |
| 6 | Havertz | ARS | £7.5m | 0.848 | 5.10 | 1147 |
| 7 | Barry | EVE | £5.7m | 0.814 | 4.94 | 1422 |
| 8 | Evanilson | BOU | £6.6m | 0.814 | 5.57 | 1341 |

### Most similar to B.Fernandes (MUN, MID, £11.7m, 5.73 pts/90)

| # | Player | Team | Price | Similarity | Pts/90 | Minutes |
|---|---|---|---|---|---|---|
| 1 | Rudoni | COV | £5.0m | 0.946 | 5.41 | 1215 |
| 2 | Rogers | CHE | £8.1m | 0.893 | 4.82 | 1420 |
| 3 | Gibbs-White | NFO | £8.0m | 0.837 | 4.60 | 1350 |
| 4 | Cherki | MCI | £7.4m | 0.821 | 7.77 | 695 |
| 5 | Foden | MCI | £6.7m | 0.814 | 4.74 | 494 |
| 6 | Palmer | CHE | £9.5m | 0.812 | 4.41 | 1348 |
| 7 | Neto | CHE | £6.6m | 0.807 | 5.45 | 1206 |
| 8 | Mbeumo | MUN | £7.5m | 0.804 | 4.48 | 1246 |

### Most similar to Gabriel (ARS, DEF, £8.4m, 5.31 pts/90)

| # | Player | Team | Price | Similarity | Pts/90 | Minutes |
|---|---|---|---|---|---|---|
| 1 | Van Hecke | TOT | £5.1m | 0.897 | 5.42 | 1395 |
| 2 | Muharemović | LEE | £5.5m | 0.868 | 5.06 | 1530 |
| 3 | Virgil | LIV | £6.4m | 0.777 | 4.00 | 1260 |
| 4 | Konsa | ARS | £4.5m | 0.777 | 5.20 | 1091 |
| 5 | Vuskovic | BHA | £5.6m | 0.775 | 6.31 | 1470 |
| 6 | Silva | BOU | £5.3m | 0.753 | 4.47 | 1530 |
| 7 | Araujo | LIV | £5.5m | 0.731 | 5.19 | 1109 |
| 8 | Ajer | BRE | £4.7m | 0.728 | 4.69 | 1440 |

### Most similar to Verbruggen (BHA, GKP, £5.0m, 5.71 pts/90)

| # | Player | Team | Price | Similarity | Pts/90 | Minutes |
|---|---|---|---|---|---|---|
| 1 | Trafford | LEE | £5.2m | 0.954 | 5.00 | 1530 |
| 2 | Kinsky | TOT | £4.5m | 0.926 | 4.18 | 1530 |
| 3 | Raya | ARS | £6.2m | 0.923 | 4.57 | 1419 |
| 4 | Suzuki | AVL | £5.1m | 0.915 | 3.94 | 1440 |
| 5 | Tzolakis | HUL | £4.7m | 0.906 | 5.18 | 1530 |
| 6 | Kelleher | BRE | £5.0m | 0.901 | 4.11 | 1380 |
| 7 | A.Becker | LIV | £5.5m | 0.896 | 4.00 | 1530 |
| 8 | Roefs | SUN | £4.8m | 0.869 | 3.76 | 1530 |

The Haaland list is the scouting use case in miniature: the closest profile
shapes are far cheaper than £15.9m — but check the
Minutes column before shortlisting anyone. Some lookalikes sit just above the
450-minute threshold, so their per-90 rates (and pts/90) are small-sample
estimates, while others have a full season of minutes behind a slightly lower
similarity. Similarity deliberately ignores price, minutes and quality; a
scout's next question — *why* is the lookalike cheaper (minutes? team?
finishing variance, see `xg_overperformance_per90`)? — is what the percentile
profile and `--min-minutes` / `--max-price` filters are for.

## Dashboard

`dashboard.html` is fully standalone (embedded CSS/JS/data, SVG charts, no
CDN): similarity explorer for the top 80 players by points
(radar + optional overlay comparison + neighbour table), PCA archetype
scatter for all 293 pooled players, archetype cards, k-selection table
and the Haaland worked example.

The **Scout shortlist** section (nav-linked, under the explorer) turns
lookalikes into a working shortlist:

- **Role-fit scoring** against six transparent templates (penalty-box
  finisher, creator/playmaker, all-round attacker, defensive anchor,
  clean-sheet defender, shot-stopper): a weighted mean of
  within-position radar percentiles, so 80 ≈ an 80th-percentile
  profile for that role, with strongest/weakest drivers named
  (Haaland scores 97.9 as a penalty-box finisher).
- **Value filters** on the neighbour list: max price, min. minutes,
  min. role-fit, plus points/90 per £m. There is no age field in the
  FPL snapshot, so value is price-based and labelled as such.
- **Shortlist** add/remove/clear (de-duplicated by name+team, since
  web names repeat), persisted in the browser, with **CSV/JSON
  export**; export buttons disable while the list is empty.
- **Comparison table** for the two explorer players: axis-by-axis
  radar deltas and leaders, price/pts-per-90 deltas, and a warning
  when percentiles are cross-position (not like-for-like).

The logic lives in `src/scouting.py` as pure functions on plain player
dicts and is mirrored exactly by the dashboard JavaScript; neighbour
rows in the payload now carry their radar profile so lookalikes can be
role-fitted too.

## Design & UX

The [standalone dashboard](dashboard.html) follows the portfolio's dark
premium language: deep-navy surface (`#0B1220`), slate cards (`#111C30`),
off-white text with muted blue-grey secondary labels, and archetype colours
used sparingly so clusters stay legible. Typography is the native system
stack for instant offline rendering. Interactivity centres on exploration:
an SVG PCA scatter, a radar explorer, and player selectors that recompute
percentile profiles and nearest neighbours in the browser — one file, no CDN.

```mermaid
flowchart LR
    A[FPL API snapshot] --> B[Per-90 features + percentiles]
    B --> C[Winsorise + scale]
    C --> D[PCA + KMeans archetypes]
    C --> E[Cosine similarity, same position]
    D --> F[dashboard.html + CLI]
    E --> F
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/build.py                      # live fetch -> CSV, metrics, dashboard, README
python src/build.py --min-minutes 600    # stricter pool

python src/find_similar.py "Haaland" --top 10
python src/find_similar.py "B.Fernandes" --top 5 --max-price 7.5
python src/find_similar.py "Gabriel" --all-positions --json

python -m pytest tests -q   # 52 tests incl. role-fit/shortlist/export
```

`find_similar.py` works offline from `players_features.csv`; re-run
`build.py` to refresh the snapshot. Name lookup is accent-insensitive
(`"Joao Pedro"` finds João Pedro) and suggests alternatives on a miss.

## Limitations

- **FPL aggregates only** — no event/tracking data, no opponent strength,
  home/away or game-state splits, no passing/progression detail beyond
  creativity/influence. Two players can look similar here and play very
  differently.
- **Team context** (clean sheets, goals conceded, xGC) is baked into
  DEF/GKP profiles; archetypes partly cluster teams, not just players.
- **Small samples:** 450 minutes is a compromise; per-90 rates are still
  noisy, and Gameweek 17 was unfinished at fetch, so minutes/points are a moving
  snapshot.
- **Similarity ≠ quality or forecast.** It ignores price, age, contract,
  injury status (`status` is in the CSV) and future fixtures by design.
- KMeans assumes spherical clusters in scaled space; borderline players
  (e.g. attacking full-backs among creators) are features, not errors —
  check their percentile profile before trusting the label.

## Next steps

- Blend in event data (FBref/Understat-style xG chains, progressive actions)
  and opponent-adjust the defensive features.
- Similarity with quality weighting / age curves for recruitment shortlists.
- Track archetype migration and neighbour stability gameweek to gameweek.

---

<div align="center">

Part of the **Soham Dhuri** portfolio · [All projects](../../) · [LinkedIn](https://www.linkedin.com/in/soham-dhuri-79920936b)

</div>
