"""Model tests: PCA variance, clustering coverage, input guards.

Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.features import MODEL_FEATURES, build_player_frame, per90
from src.model import (_knee_point, fit_archetypes, fit_pca, prepare_matrix,
                       select_k)


def make_pool(n=60, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        row = {"name": f"P{i}", "full_name": f"P{i}", "team": "TST",
               "position": ["GKP", "DEF", "MID", "FWD"][i % 4],
               "price": 5.0, "minutes": 1000, "total_points": i,
               "points_per90": 3.0}
        for feature in MODEL_FEATURES:
            row[feature] = float(abs(rng.randn()))
        rows.append(row)
    return pd.DataFrame(rows)


class TestPCA(unittest.TestCase):
    def test_explained_variance_sums_to_one_and_decreases(self):
        df = make_pool()
        x_scaled, _, _ = prepare_matrix(df)
        out, summary = fit_pca(df, x_scaled)
        ev = summary["explained_variance_ratio"]
        self.assertAlmostEqual(sum(ev), 1.0, places=9)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in ev))
        self.assertTrue(all(ev[i] >= ev[i + 1] - 1e-12
                            for i in range(len(ev) - 1)))
        self.assertEqual(len(out), len(df))
        self.assertTrue(out[["pc1", "pc2"]].notna().all().all())

    def test_single_player_rejected_clearly(self):
        df = make_pool(n=1)
        x_scaled, _, _ = prepare_matrix(df)
        with self.assertRaises(ValueError):
            fit_pca(df, x_scaled)


class TestClustering(unittest.TestCase):
    def test_labels_cover_every_player(self):
        df = make_pool()
        x_scaled, _, _ = prepare_matrix(df)
        out, summaries = fit_archetypes(df, x_scaled, k=4)
        self.assertEqual(int(out["archetype"].notna().sum()), len(df))
        self.assertEqual(sorted(out["archetype_id"].unique()), [0, 1, 2, 3])
        self.assertEqual(sum(s["size"] for s in summaries), len(df))

    def test_k_out_of_range_rejected(self):
        df = make_pool(n=10)
        x_scaled, _, _ = prepare_matrix(df)
        with self.assertRaises(ValueError):
            fit_archetypes(df, x_scaled, k=11)
        with self.assertRaises(ValueError):
            fit_archetypes(df, x_scaled, k=0)

    def test_select_k_needs_enough_players(self):
        with self.assertRaises(ValueError):
            select_k(np.random.RandomState(0).randn(4, 3))

    def test_knee_point_constant_inertia_is_zero_not_nan(self):
        knees = _knee_point([3, 4, 5], [100.0, 100.0, 100.0])
        self.assertTrue(all(v == 0.0 for v in knees.values()))


class TestPrepareMatrix(unittest.TestCase):
    def test_nan_feature_rejected_clearly(self):
        df = make_pool()
        df.loc[0, "goals_per90"] = np.nan
        with self.assertRaises(ValueError):
            prepare_matrix(df)

    def test_scaled_columns_have_zero_mean(self):
        x_scaled, _, _ = prepare_matrix(make_pool())
        np.testing.assert_allclose(x_scaled.mean(axis=0), 0.0, atol=1e-9)


class TestPer90Guards(unittest.TestCase):
    def test_per90_zero_minutes_rejected(self):
        with self.assertRaises(ValueError):
            per90(1, 0)

    def test_zero_minute_player_excluded_even_at_zero_threshold(self):
        data = {"teams": [{"id": 1, "short_name": "TST", "name": "Test"}],
                "elements": [
                    {"id": 1, "web_name": "Zero", "first_name": "Z",
                     "second_name": "Z", "team": 1, "element_type": 4,
                     "minutes": 0, "now_cost": 50,
                     "selected_by_percent": "1.0", "form": "1.0",
                     "status": "a", "total_points": 0},
                    {"id": 2, "web_name": "Regular", "first_name": "R",
                     "second_name": "R", "team": 1, "element_type": 4,
                     "minutes": 900, "now_cost": 50,
                     "selected_by_percent": "1.0", "form": "1.0",
                     "status": "a", "total_points": 50},
                ]}
        df = build_player_frame(data, min_minutes=0)
        self.assertEqual(list(df["name"]), ["Regular"])


if __name__ == "__main__":
    unittest.main()
