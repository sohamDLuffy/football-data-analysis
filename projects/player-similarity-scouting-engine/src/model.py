"""Scaling, PCA and KMeans archetypes.

- Winsorise each model feature to its 1st-99th percentile, then
  StandardScaler. Without this, one extreme outlier (e.g. Haaland's goals)
  stretches a whole axis and every distance becomes "distance from Haaland".
- k is chosen from the elbow (knee of the inertia curve, axes normalised)
  over k = 3..10, restricted to k >= 5: silhouette alone prefers k = 3,
  which only separates goalkeepers / defenders / attackers and is too coarse
  to scout with. Silhouette is reported for every k as a sanity check and
  the chosen k's silhouette is compared with the best granular alternative.
- Archetype names are assigned by transparent rules on the cluster centroid
  (in z-score space) plus position mix, so a refresh re-labels itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    from .features import MODEL_FEATURES
except ImportError:  # running as a loose script inside src/
    from features import MODEL_FEATURES

RANDOM_STATE = 42
MIN_ARCHETYPES = 5
K_RANGE = range(3, 11)


def prepare_matrix(df: pd.DataFrame, features: list[str] = MODEL_FEATURES):
    """Winsorise (1-99%) + StandardScaler. Returns (X_scaled, scaler, clips)."""
    raw = df[features].astype(float)
    if not np.isfinite(raw.to_numpy()).all():
        bad = [f for f in features if not np.isfinite(raw[f]).all()]
        raise ValueError(f"model features contain NaN/inf: {bad}")
    lower, upper = raw.quantile(0.01), raw.quantile(0.99)
    clipped = raw.clip(lower=lower, upper=upper, axis=1)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(clipped)
    clips = {f: {"lower_1pct": float(lower[f]), "upper_99pct": float(upper[f])}
             for f in features}
    return x_scaled, scaler, clips


def _knee_point(ks: list[int], inertia: list[float]) -> dict[int, float]:
    """Distance from each (k, inertia) point to the chord, axes normalised."""
    def _normalise(values):
        values = np.array(values, float)
        span = values.max() - values.min()
        # Constant input (e.g. identical inertia for every k) has no knee;
        # return zeros instead of NaN distances.
        return (values - values.min()) / span if span else np.zeros_like(values)

    x = _normalise(ks)
    y = _normalise(inertia)
    p1, p2 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    chord = p2 - p1
    # 2-D cross product (z-component); np.cross no longer accepts 2-D vectors.
    dist = [abs(chord[0] * (p1[1] - yi) - chord[1] * (p1[0] - xi))
            / np.linalg.norm(chord) for xi, yi in zip(x, y)]
    return {k: float(d) for k, d in zip(ks, dist)}


def select_k(x_scaled: np.ndarray) -> tuple[int, list[dict]]:
    """Evaluate k = 3..10; choose the elbow knee among k >= MIN_ARCHETYPES."""
    if len(x_scaled) <= max(K_RANGE):
        raise ValueError(
            f"select_k needs more than {max(K_RANGE)} players "
            f"(silhouette is undefined for k >= n), got {len(x_scaled)}")
    table = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(x_scaled)
        table.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette": float(silhouette_score(x_scaled, km.labels_)),
            "cluster_sizes": sorted((int(s) for s in np.bincount(km.labels_)), reverse=True),
        })
    knees = _knee_point([r["k"] for r in table], [r["inertia"] for r in table])
    for row in table:
        row["knee_distance"] = knees[row["k"]]
    candidates = [r for r in table if r["k"] >= MIN_ARCHETYPES]
    chosen = max(candidates, key=lambda r: r["knee_distance"])["k"]
    return chosen, table


def name_archetype(z: dict[str, float], position_mix: dict[str, int]) -> str:
    """Rule-based label from centroid z-scores. Order matters."""
    total = sum(position_mix.values()) or 1
    gkp_share = position_mix.get("GKP", 0) / total
    def_share = position_mix.get("DEF", 0) / total
    attack = z.get("goals_per90", 0) + z.get("xg_per90", 0)
    creation = z.get("creativity_per90", 0) + z.get("xa_per90", 0) + z.get("assists_per90", 0)
    if gkp_share > 0.8 or z.get("saves_per90", 0) > 2.0:
        return "Goalkeepers (shot-stoppers)"
    if attack > 1.6 and creation > 1.2:
        return "Creator-finishers"
    if attack > 1.2:
        return "Penalty-box finishers"
    if creation > 1.6:
        return "Creators / playmakers"
    if z.get("cbi_per90", 0) > 0.9 and def_share > 0.7:
        return "Centre-back anchors"
    if z.get("clean_sheets_per90", 0) > 0.5 and attack < 0:
        return "Clean-sheet regulars (strong-team context)"
    if z.get("goals_conceded_per90", 0) > 0.5 and z.get("clean_sheets_per90", 0) < -0.3:
        return "Defensive workers in leaky teams"
    if z.get("recoveries_per90", 0) + z.get("tackles_per90", 0) > 0.8:
        return "Ball-winning midfielders"
    top = sorted(z.items(), key=lambda kv: -kv[1])[:2]
    return "All-rounders (" + ", ".join(t[0].replace("_per90", "") for t in top) + ")"


def fit_archetypes(df: pd.DataFrame, x_scaled: np.ndarray, k: int):
    """KMeans at the chosen k; clusters re-ordered by mean BPS/90 (best first)."""
    if not 1 <= k <= len(df):
        raise ValueError(f"k must be between 1 and n_players ({len(df)}), got {k}")
    km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit(x_scaled)
    labels = km.labels_
    order = sorted(range(k),
                   key=lambda c: -df.loc[labels == c, "bps_per90"].mean())
    remap = {old: new for new, old in enumerate(order)}
    df = df.copy()
    df["archetype_id"] = [remap[label] for label in labels]

    summaries, used_names = [], {}
    for new_id, old_id in enumerate(order):
        mask = labels == old_id
        group = df[mask]
        centroid_z = {f: float(x_scaled[mask, i].mean())
                      for i, f in enumerate(MODEL_FEATURES)}
        position_mix = {str(p): int(n) for p, n in group["position"].value_counts().items()}
        name = name_archetype(centroid_z, position_mix)
        if name in used_names:  # keep labels unique on a refresh
            used_names[name] += 1
            name = f"{name} #{used_names[name]}"
        else:
            used_names[name] = 1
        # Exemplars = closest to the centroid in scaled space.
        dist = np.linalg.norm(x_scaled[mask] - km.cluster_centers_[old_id], axis=1)
        exemplars = group.iloc[np.argsort(dist)[:5]]
        summaries.append({
            "archetype_id": new_id,
            "name": name,
            "size": int(mask.sum()),
            "position_mix": position_mix,
            "centroid_z": centroid_z,
            "centroid_means": {f: float(group[f].mean()) for f in MODEL_FEATURES},
            "top_traits": [t for t, _ in sorted(centroid_z.items(),
                                                key=lambda kv: -kv[1])[:4]],
            "exemplars_closest_to_centroid": [
                {"name": r.name, "team": r.team, "position": r.position}
                for r in exemplars.itertuples()],
            "top_by_points": [
                {"name": r.name, "team": r.team, "position": r.position,
                 "total_points": int(r.total_points)}
                for r in group.nlargest(5, "total_points").itertuples()],
            "mean_price": float(group["price"].mean()),
            "mean_points_per90": float(group["points_per90"].mean()),
        })
    name_by_id = {s["archetype_id"]: s["name"] for s in summaries}
    df["archetype"] = df["archetype_id"].map(name_by_id)
    return df, summaries


def fit_pca(df: pd.DataFrame, x_scaled: np.ndarray):
    """Full PCA; PC1/PC2 coordinates added to the frame for the scatter."""
    if len(df) < 2 or x_scaled.shape[1] < 2:
        raise ValueError("fit_pca needs at least 2 players and 2 features "
                         f"(got {len(df)} players, {x_scaled.shape[1]} features)")
    pca = PCA(random_state=RANDOM_STATE).fit(x_scaled)
    coords = pca.transform(x_scaled)
    df = df.copy()
    df["pc1"], df["pc2"] = coords[:, 0], coords[:, 1]
    loadings = {}
    for i in range(min(3, len(MODEL_FEATURES))):
        pairs = sorted(zip(MODEL_FEATURES, pca.components_[i]),
                       key=lambda kv: -abs(kv[1]))
        loadings[f"pc{i + 1}"] = [{"feature": f, "loading": float(v)} for f, v in pairs]
    summary = {
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "cumulative_variance_pc1_pc2": float(pca.explained_variance_ratio_[:2].sum()),
        "cumulative_variance_first5": float(pca.explained_variance_ratio_[:5].sum()),
        "loadings_top": loadings,
    }
    return df, summary
