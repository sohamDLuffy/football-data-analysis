"""Cosine-similarity nearest neighbours, position-filtered by default.

Similarity is computed on the winsorised, StandardScaler-scaled model
features, so it measures the *shape* of a player's profile (finisher vs
creator vs anchor) rather than raw volume or price. Price / minutes filters
are applied to the neighbour list afterwards — that is the scouting use
case: "who plays like X, in X's position, for less money?"
"""
from __future__ import annotations

import difflib
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .model import prepare_matrix
except ImportError:
    from model import prepare_matrix


def normalize_name(text: str) -> str:
    """Lowercase, strip accents/punctuation: 'João Pedro' -> 'joao pedro'."""
    text = str(text).replace("ß", "ss").replace("ø", "o").replace("Ø", "o")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).strip()


def find_player(df: pd.DataFrame, query: str) -> int:
    """Row index for a name query (exact -> substring -> fuzzy)."""
    q = normalize_name(query)
    names = df["name"].map(normalize_name)
    full = df["full_name"].map(normalize_name) if "full_name" in df else names
    for series in (names, full):
        exact = df.index[series == q]
        if len(exact):
            return int(exact[0])
    contains = df.index[names.str.contains(re.escape(q), na=False) |
                        full.str.contains(re.escape(q), na=False)]
    if len(contains) == 1:
        return int(contains[0])
    if len(contains) > 1:
        options = ", ".join(df.loc[contains, "name"].head(8))
        raise ValueError(f"'{query}' matches several players: {options}. Be more specific.")
    close = difflib.get_close_matches(q, list(names), n=5, cutoff=0.6)
    suggestions = ", ".join(df.loc[names.isin(close), "name"]) if close else "none"
    raise ValueError(f"No player matching '{query}' in the pool. Did you mean: {suggestions}?")


def similar_players(df: pd.DataFrame, query: str, top: int = 10,
                    same_position: bool = True, max_price: float | None = None,
                    min_minutes: int | None = None,
                    x_scaled: np.ndarray | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Return (target row, neighbour frame with a `similarity` column)."""
    df = df.reset_index(drop=True)
    if x_scaled is None:
        x_scaled, _, _ = prepare_matrix(df)
    idx = find_player(df, query)
    target = df.iloc[idx]
    sims = cosine_similarity(x_scaled[idx].reshape(1, -1), x_scaled)[0]

    out = df.copy()
    out["similarity"] = sims
    out = out.drop(index=idx)
    if same_position:
        out = out[out["position"] == target["position"]]
    if max_price is not None:
        out = out[out["price"] <= max_price]
    if min_minutes is not None:
        out = out[out["minutes"] >= min_minutes]
    out = out.sort_values("similarity", ascending=False).head(top)
    return target, out.reset_index(drop=True)
