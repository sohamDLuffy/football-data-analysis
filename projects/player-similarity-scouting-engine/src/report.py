"""Render README.md from the computed metrics, so the numbers in the
README always match metrics.json / players_features.csv for that snapshot."""
from __future__ import annotations


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_readme(metrics: dict) -> str:
    meta, pool = metrics["snapshot"], metrics["pool"]
    gw = (meta.get("current_gameweek") or {}).get("name", "current gameweek")
    nxt = (meta.get("next_gameweek") or {}).get("name", "")
    k = metrics["kmeans"]
    var = metrics["pca"]["explained_variance_ratio"]
    loadings = metrics["pca"]["loadings_top"]

    def top_loadings(pc: str, n: int = 5) -> str:
        return ", ".join(f"{r['feature']} ({r['loading']:+.2f})"
                         for r in loadings[pc][:n])

    k_rows = "\n".join(
        f"| {r['k']}{' **← chosen**' if r['k'] == k['chosen_k'] else ''} | "
        f"{r['inertia']:.0f} | {r['silhouette']:.3f} | {r['knee_distance']:.3f} | "
        f"{', '.join(map(str, r['cluster_sizes']))} |"
        for r in k["k_selection"])

    arch_rows = "\n".join(
        f"| {a['name']} | {a['size']} | "
        f"{', '.join(f'{p} {n}' for p, n in a['position_mix'].items())} | "
        f"{', '.join(t.replace('_per90', '') for t in a['top_traits'])} | "
        f"{', '.join(e['name'] for e in a['exemplars_closest_to_centroid'][:3])} | "
        f"£{a['mean_price']:.1f}m | {a['mean_points_per90']:.2f} |"
        for a in metrics["archetypes"])

    examples = ""
    for ex in metrics["example_queries"]:
        t = ex["target"]
        rows = "\n".join(
            f"| {i} | {n['name']} | {n['team']} | £{n['price']:.1f}m | "
            f"{n['similarity']:.3f} | {n['points_per90']:.2f} | {n['minutes']} |"
            for i, n in enumerate(ex["neighbours"], 1))
        examples += f"""
### Most similar to {t['name']} ({t['team']}, {t['position']}, £{t['price']:.1f}m, {t['points_per90']:.2f} pts/90)

| # | Player | Team | Price | Similarity | Pts/90 | Minutes |
|---|---|---|---|---|---|---|
{rows}
"""

    pos_counts = ", ".join(f"{p} {n}" for p, n in pool["by_position"].items())
    features = ", ".join(f"`{f}`" for f in metrics["model_features"])

    return f"""# Player Similarity & Scouting Engine ⚽🔍

**Portfolio project — Soham Dhuri**
Who plays like whom? What player archetypes exist in the Premier League right
now, and where are the cheaper lookalikes? This project builds per-90 player
profiles from the official FPL API, clusters them into archetypes
(PCA + KMeans), and answers "find me players like X" with position-filtered
cosine similarity — via a CLI and a standalone dashboard.

> Similarity measures profile *shape*, not quality or future performance.
> Not betting advice.

## Snapshot (real data, live fetch)

- **Source:** official Fantasy Premier League API, `bootstrap-static`
  ({meta['source_url']})
- **Fetched:** {meta['fetched_at_ist']} · **{gw}** was the current gameweek
  (in progress at fetch; next: {nxt})
- **Payload:** {meta['players_in_payload']} players, {meta['teams_in_payload']} teams
- **Pool:** {pool['players']} players with **≥ {pool['min_minutes']} minutes**
  ({pos_counts}). The threshold is ~5 full matches: below it, per-90 rates are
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

**Model features ({len(metrics['model_features'])})** — the non-redundant subset used for
scaling/PCA/KMeans/similarity: {features}.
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

PC1 explains {_pct(var[0])}, PC2 {_pct(var[1])} (together
{_pct(metrics['pca']['cumulative_variance_pc1_pc2'])}); the first five PCs keep
{_pct(metrics['pca']['cumulative_variance_first5'])}.

- **PC1** (attacking output / BPS): {top_loadings('pc1')}
- **PC2** (team defensive context): {top_loadings('pc2')}
- **PC3**: {top_loadings('pc3')}

Honest read: PC2 being clean-sheets-vs-conceded means defender/GK profiles
carry a large dose of *team* context, not just individual skill. The
archetypes below show the same effect and are labelled accordingly.

### Choosing k

| k | Inertia | Silhouette | Knee distance | Cluster sizes |
|---|---|---|---|---|
{k_rows}

{k['selection_rationale']}

### Archetypes (k = {k['chosen_k']})

| Archetype | n | Position mix | Defining traits (centroid) | Exemplars (closest to centroid) | Mean price | Mean pts/90 |
|---|---|---|---|---|---|---|
{arch_rows}

### Example similarity queries (same position only)
{examples}
The Haaland list is the scouting use case in miniature: the closest profile
shapes are far cheaper than £{metrics['example_queries'][0]['target']['price']:.1f}m — but check the
Minutes column before shortlisting anyone. Some lookalikes sit just above the
{pool['min_minutes']}-minute threshold, so their per-90 rates (and pts/90) are small-sample
estimates, while others have a full season of minutes behind a slightly lower
similarity. Similarity deliberately ignores price, minutes and quality; a
scout's next question — *why* is the lookalike cheaper (minutes? team?
finishing variance, see `xg_overperformance_per90`)? — is what the percentile
profile and `--min-minutes` / `--max-price` filters are for.

## Dashboard

`dashboard.html` is fully standalone (embedded CSS/JS/data, SVG charts, no
CDN): similarity explorer for the top {metrics['dashboard_top_players']} players by points
(radar + optional overlay comparison + neighbour table), PCA archetype
scatter for all {pool['players']} pooled players, archetype cards, k-selection table
and the Haaland worked example.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/build.py                      # live fetch -> CSV, metrics, dashboard, README
python src/build.py --min-minutes 600    # stricter pool

python src/find_similar.py "Haaland" --top 10
python src/find_similar.py "B.Fernandes" --top 5 --max-price 7.5
python src/find_similar.py "Gabriel" --all-positions --json

python -m unittest discover -s tests -v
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
  noisy, and {gw} was unfinished at fetch, so minutes/points are a moving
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
"""
