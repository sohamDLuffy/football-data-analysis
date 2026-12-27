"""End-to-end pipeline: live FPL fetch -> features -> archetypes ->
players_features.csv + metrics.json + dashboard.html + README.md.

Usage:  python src/build.py [--min-minutes 450] [--top-players 80]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import render_dashboard          # noqa: E402
from features import (MIN_MINUTES, MODEL_FEATURES,  # noqa: E402
                      add_percentiles, build_player_frame)
from fetch_data import fetch_bootstrap, snapshot_metadata  # noqa: E402
from model import fit_archetypes, fit_pca, prepare_matrix, select_k  # noqa: E402
from report import render_readme                # noqa: E402
from similarity import similar_players          # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_QUERIES = ["Haaland", "B.Fernandes", "Gabriel", "Verbruggen"]


def _round(obj, ndigits: int = 4):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, ndigits) for v in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-minutes", type=int, default=MIN_MINUTES)
    parser.add_argument("--top-players", type=int, default=80,
                        help="players embedded in the dashboard explorer")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    data = fetch_bootstrap()
    meta = snapshot_metadata(data)
    current_gw = (meta.get("current_gameweek") or {}).get("id")
    print(f"Fetched {meta['players_in_payload']} players at {meta['fetched_at_ist']} "
          f"({(meta.get('current_gameweek') or {}).get('name')})")

    df = add_percentiles(build_player_frame(data, args.min_minutes, current_gw))
    print(f"Pool: {len(df)} players >= {args.min_minutes} minutes "
          f"{df['position'].value_counts().to_dict()}")

    x_scaled, scaler, clips = prepare_matrix(df)
    chosen_k, k_table = select_k(x_scaled)
    best_sil = max(k_table, key=lambda r: r["silhouette"])
    granular = [r for r in k_table if r["k"] >= 5]
    best_granular = max(granular, key=lambda r: r["silhouette"])
    chosen_row = next(r for r in k_table if r["k"] == chosen_k)
    rationale = (
        f"Silhouette alone prefers k = {best_sil['k']} ({best_sil['silhouette']:.3f}), "
        f"which only separates goalkeepers / defenders / attackers — too coarse to scout "
        f"with. The elbow (knee of the normalised inertia curve) falls at k = {chosen_k} "
        f"among granular solutions (k >= 5), with silhouette {chosen_row['silhouette']:.3f}, "
        f"within {abs(best_granular['silhouette'] - chosen_row['silhouette']):.3f} of the best "
        f"granular alternative (k = {best_granular['k']}, {best_granular['silhouette']:.3f}). "
        f"k = {chosen_k} also separates pure centre-back anchors from clean-sheet regulars "
        f"and creators from finishers, which smaller k merges. Chosen: k = {chosen_k}."
    )
    print(rationale)

    df, archetypes = fit_archetypes(df, x_scaled, chosen_k)
    df, pca_summary = fit_pca(df, x_scaled)
    for a in archetypes:
        print(f"  archetype {a['archetype_id']}: {a['name']} (n={a['size']}, {a['position_mix']})")
    print(f"PCA: PC1 {pca_summary['explained_variance_ratio'][0]:.3f}, "
          f"PC2 {pca_summary['explained_variance_ratio'][1]:.3f}, "
          f"cumulative {pca_summary['cumulative_variance_pc1_pc2']:.3f}")

    examples = []
    for query in EXAMPLE_QUERIES:
        try:
            target, neighbours = similar_players(df, query, top=8, x_scaled=x_scaled)
        except ValueError as exc:
            print(f"  example query skipped: {exc}")
            continue
        examples.append({
            "query": query,
            "target": {"name": target["name"], "team": target["team"],
                       "position": target["position"], "price": float(target["price"]),
                       "minutes": int(target["minutes"]),
                       "points_per90": float(target["points_per90"]),
                       "archetype": target["archetype"]},
            "neighbours": [{
                "name": n.name, "team": n.team, "position": n.position,
                "price": float(n.price), "minutes": int(n.minutes),
                "similarity": float(n.similarity),
                "points_per90": float(n.points_per90), "archetype": n.archetype,
            } for n in neighbours.itertuples()],
        })
        print(f"  similar to {query}: " +
              ", ".join(f"{n['name']} ({n['similarity']:.3f})"
                        for n in examples[-1]["neighbours"][:5]))

    metrics = _round({
        "snapshot": meta,
        "pool": {
            "min_minutes": args.min_minutes,
            "min_minutes_rationale": "~5 full matches; below this per-90 rates are noise-dominated",
            "players": int(len(df)),
            "by_position": {str(p): int(n) for p, n in df["position"].value_counts().items()},
        },
        "model_features": MODEL_FEATURES,
        "preprocessing": {
            "winsorise_percentiles": [1, 99],
            "clip_bounds": clips,
            "scaler": "StandardScaler",
            "scaler_mean": {f: float(m) for f, m in zip(MODEL_FEATURES, scaler.mean_)},
            "scaler_scale": {f: float(s) for f, s in zip(MODEL_FEATURES, scaler.scale_)},
        },
        "percentiles": "within position, 100 = best; goals conceded/xGC/cards inverted",
        "pca": pca_summary,
        "kmeans": {"chosen_k": chosen_k, "k_selection": k_table,
                   "selection_rationale": rationale,
                   "random_state": 42, "n_init_selection": 20, "n_init_final": 50},
        "archetypes": archetypes,
        "example_queries": examples,
        "dashboard_top_players": args.top_players,
        "environment": {"python": platform.python_version(),
                        "scikit_learn": sklearn.__version__},
    })

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out / "players_features.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    (out / "dashboard.html").write_text(render_dashboard(df, metrics, x_scaled))
    (out / "README.md").write_text(render_readme(metrics))
    print(f"Wrote players_features.csv, metrics.json, dashboard.html, README.md to {out}")


if __name__ == "__main__":
    main()
