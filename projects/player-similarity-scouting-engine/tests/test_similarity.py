"""Similarity tests: identical profiles rank first, position filter holds,
self is excluded, price filter applies, name lookup is accent-insensitive."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.features import MODEL_FEATURES
from src.model import name_archetype
from src.similarity import find_player, normalize_name, similar_players


def make_pool():
    rows = []
    profiles = {
        # name, position, price, goals/90-ish scale factor
        "Target": ("FWD", 12.0, 1.0),
        "Clone": ("FWD", 6.0, 1.0),        # identical profile, cheaper
        "NearClone": ("FWD", 7.0, 0.9),
        "Different": ("FWD", 5.0, 0.1),
        "MidClone": ("MID", 6.5, 1.0),     # identical but wrong position
        "João Pedro": ("FWD", 7.5, 0.5),
    }
    for name, (pos, price, scale) in profiles.items():
        row = {"name": name, "full_name": name, "team": "TST", "position": pos,
               "price": price, "minutes": 1000, "total_points": 50}
        for i, feature in enumerate(MODEL_FEATURES):
            row[feature] = scale * (i + 1) / 10.0
        rows.append(row)
    return pd.DataFrame(rows)


class TestSimilarity(unittest.TestCase):
    def setUp(self):
        self.df = make_pool()

    def test_identical_profile_ranks_first_with_similarity_near_1(self):
        _, neighbours = similar_players(self.df, "Target", top=3)
        self.assertEqual(neighbours.iloc[0]["name"], "Clone")
        self.assertGreater(neighbours.iloc[0]["similarity"], 0.99)

    def test_self_is_excluded(self):
        _, neighbours = similar_players(self.df, "Target", top=10)
        self.assertNotIn("Target", set(neighbours["name"]))

    def test_position_filter_excludes_other_positions(self):
        _, neighbours = similar_players(self.df, "Target", top=10)
        self.assertNotIn("MidClone", set(neighbours["name"]))
        self.assertTrue((neighbours["position"] == "FWD").all())

    def test_all_positions_includes_midfielder(self):
        _, neighbours = similar_players(self.df, "Target", top=10, same_position=False)
        self.assertIn("MidClone", set(neighbours["name"]))

    def test_max_price_filter(self):
        _, neighbours = similar_players(self.df, "Target", top=10, max_price=6.0)
        self.assertTrue((neighbours["price"] <= 6.0).all())
        self.assertEqual(neighbours.iloc[0]["name"], "Clone")

    def test_neighbours_sorted_descending(self):
        _, neighbours = similar_players(self.df, "Target", top=10)
        sims = list(neighbours["similarity"])
        self.assertEqual(sims, sorted(sims, reverse=True))


class TestNameLookup(unittest.TestCase):
    def test_normalize_strips_accents(self):
        self.assertEqual(normalize_name("João Pedro"), "joao pedro")
        self.assertEqual(normalize_name("Groß"), "gross")

    def test_accent_insensitive_lookup(self):
        df = make_pool()
        self.assertEqual(df.iloc[find_player(df, "joao pedro")]["name"], "João Pedro")

    def test_unknown_player_raises_with_suggestions(self):
        with self.assertRaises(ValueError):
            find_player(make_pool(), "Zzzzz")


class TestArchetypeNaming(unittest.TestCase):
    def test_goalkeeper_rule(self):
        z = {f: 0.0 for f in MODEL_FEATURES}
        z["saves_per90"] = 3.5
        self.assertIn("Goalkeepers", name_archetype(z, {"GKP": 21}))

    def test_finisher_rule(self):
        z = {f: 0.0 for f in MODEL_FEATURES}
        z.update({"goals_per90": 1.4, "xg_per90": 1.2})
        self.assertEqual(name_archetype(z, {"FWD": 20, "MID": 5}),
                         "Penalty-box finishers")


if __name__ == "__main__":
    unittest.main()


class TestEdgeCases(unittest.TestCase):
    """Regression tests for bugs found in the 2026-12-27 test pass."""

    def test_top_must_be_positive(self):
        # head(-1) used to return almost the whole pool for --top -1.
        with self.assertRaises(ValueError):
            similar_players(make_pool(), "Target", top=-1)
        with self.assertRaises(ValueError):
            similar_players(make_pool(), "Target", top=0)

    def test_empty_or_punctuation_query_rejected(self):
        for query in ("", "   ", "!!!"):
            with self.assertRaises(ValueError):
                find_player(make_pool(), query)

    def test_duplicate_web_name_is_ambiguous_not_first_match(self):
        df = make_pool()
        dup = df.iloc[[0]].copy()
        dup["full_name"] = "Other Target"
        dup["team"] = "OTH"
        df = pd.concat([df, dup], ignore_index=True)
        with self.assertRaises(ValueError):
            find_player(df, "Target")
        # Full name still disambiguates.
        self.assertEqual(df.iloc[find_player(df, "Other Target")]["team"], "OTH")

    def test_index_targeting_bypasses_duplicate_names(self):
        df = make_pool()
        target, neighbours = similar_players(df, "ignored", top=2, index=1)
        self.assertEqual(target["name"], "Clone")
        self.assertNotIn("Clone", set(neighbours["name"]))

    def test_self_similarity_is_one_and_matrix_symmetric(self):
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity

        from src.model import prepare_matrix

        x_scaled, _, _ = prepare_matrix(make_pool())
        sims = cosine_similarity(x_scaled)
        np.testing.assert_allclose(np.diag(sims), 1.0, atol=1e-9)
        np.testing.assert_allclose(sims, sims.T, atol=1e-9)
        self.assertTrue((sims >= -1.0).all() and (sims <= 1.0).all())
