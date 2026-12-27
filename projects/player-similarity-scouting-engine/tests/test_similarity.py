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
