"""Calibration / metrics / probability-bound tests.

Run: python -m pytest tests/ -q
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.evaluate import calibration_table, compute_metrics
from src.features import distance_to_goal, shot_angle_deg


class TestGeometryBounds(unittest.TestCase):
    def test_angle_within_0_180_on_pitch_grid(self):
        for x in range(0, 121, 5):
            for y in range(0, 81, 5):
                self.assertGreaterEqual(shot_angle_deg(x, y), 0.0)
                self.assertLessEqual(shot_angle_deg(x, y), 180.0)

    def test_central_close_beats_far_wide(self):
        # Close and central: nearer goal and sees far more of it.
        self.assertLess(distance_to_goal(114, 40), distance_to_goal(85, 10))
        self.assertGreater(shot_angle_deg(114, 40), shot_angle_deg(85, 10))


class TestCalibration(unittest.TestCase):
    def test_bins_cover_every_shot(self):
        rng = np.random.RandomState(0)
        p = rng.rand(2079)
        y = (rng.rand(2079) < p).astype(int)
        table = calibration_table(y, p, n_bins=10)
        self.assertEqual(len(table), 10)
        self.assertEqual(int(table["count"].sum()), 2079)
        self.assertTrue(table["mean_pred"].is_monotonic_increasing)
        self.assertTrue(table["observed_rate"].between(0, 1).all())
        self.assertTrue(table["mean_pred"].between(0, 1).all())

    def test_fewer_shots_than_bins_gives_contiguous_bins(self):
        table = calibration_table([0, 1, 0], [0.1, 0.9, 0.3], n_bins=10)
        self.assertEqual(list(table["bin"]), [0, 1, 2])
        self.assertEqual(int(table["count"].sum()), 3)

    def test_single_shot(self):
        table = calibration_table([1], [0.5])
        self.assertEqual(len(table), 1)
        self.assertEqual(int(table["count"].iloc[0]), 1)

    def test_constant_predictions(self):
        table = calibration_table([0, 1] * 10, [0.1] * 20)
        self.assertEqual(int(table["count"].sum()), 20)

    def test_rejects_probabilities_outside_unit_interval(self):
        with self.assertRaises(ValueError):
            calibration_table([0, 1], [-0.1, 0.5])
        with self.assertRaises(ValueError):
            calibration_table([0, 1], [0.1, 1.5])

    def test_rejects_nan_and_empty(self):
        with self.assertRaises(ValueError):
            calibration_table([0, 1], [float("nan"), 0.5])
        with self.assertRaises(ValueError):
            calibration_table([], [])


class TestComputeMetrics(unittest.TestCase):
    def test_perfect_extreme_probabilities(self):
        m = compute_metrics([0, 1], [0.0, 1.0])
        self.assertEqual(m["roc_auc"], 1.0)
        self.assertEqual(m["log_loss"], 0.0)

    def test_single_class_auc_is_nan_not_crash(self):
        m = compute_metrics([0, 0, 0], [0.1, 0.2, 0.3])
        self.assertTrue(math.isnan(m["roc_auc"]))
        self.assertEqual(m["n_goals"], 0)

    def test_rejects_out_of_range_and_nan(self):
        with self.assertRaises(ValueError):
            compute_metrics([0, 1], [0.1, 1.2])
        with self.assertRaises(ValueError):
            compute_metrics([0, 1], [float("nan"), 0.5])


if __name__ == "__main__":
    unittest.main()
