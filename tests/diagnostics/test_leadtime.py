# -*- coding: utf-8 -*-
import unittest

import numpy as np

from trinity.diagnostics.leadtime import lagged_spearman, lead_time, onset
from trinity.diagnostics.metrics import auc, cluster_bootstrap_auc_ci, sign_test_p


class TestOnset(unittest.TestCase):
    def test_basic(self):
        series = [0, 0, 0, 5, 5, 5]
        self.assertEqual(onset(series, threshold=1.0, persist=2), 3)

    def test_persist_filters_blips(self):
        series = [0, 5, 0, 0, 5, 5]
        self.assertEqual(onset(series, threshold=1.0, persist=2), 4)

    def test_no_onset(self):
        self.assertIsNone(onset([0, 0, 0], threshold=1.0, persist=2))

    def test_nan_never_exceeds(self):
        series = [np.nan, np.nan, 5, 5]
        self.assertEqual(onset(series, threshold=1.0, persist=2), 2)


class TestLeadTime(unittest.TestCase):
    def test_drift_leads(self):
        drift = [0, 0, 0, 9, 9, 9, 9, 9, 9]
        kl = [0, 0, 0, 0, 0, 0, 9, 9, 9]
        # drift onset at 3, KL onset at 6 -> lead = 3
        self.assertEqual(lead_time(drift, kl, 1.0, 1.0, persist=2), 3)

    def test_none_when_missing_onset(self):
        self.assertIsNone(lead_time([0, 0, 0], [9, 9, 9], 1.0, 1.0))


class TestLaggedSpearman(unittest.TestCase):
    def test_shifted_series(self):
        rng = np.random.RandomState(0)
        base = np.cumsum(rng.standard_normal(50))
        drift = base
        kl = np.concatenate([[0.0, 0.0], base[:-2]])  # kl follows drift by 2
        curve = lagged_spearman(drift, kl, max_lag=3)
        lags = list(range(-3, 4))
        best = lags[int(np.nanargmax([c if c is not None else -2 for c in curve]))]
        self.assertEqual(best, 2)

    def test_short_series(self):
        curve = lagged_spearman([1.0, 2.0], [1.0, 2.0], max_lag=5)
        self.assertEqual(len(curve), 11)


class TestMetrics(unittest.TestCase):
    def test_auc_hand_computed(self):
        scores = [0.1, 0.4, 0.35, 0.8]
        labels = [0, 0, 1, 1]
        # pairs: (0.35>0.1)=1, (0.35>0.4)=0, (0.8>0.1)=1, (0.8>0.4)=1 -> 3/4
        self.assertAlmostEqual(auc(scores, labels), 0.75)

    def test_auc_ties(self):
        self.assertAlmostEqual(auc([1, 1, 1, 1], [0, 1, 0, 1]), 0.5)

    def test_auc_degenerate(self):
        self.assertIsNone(auc([1, 2], [1, 1]))

    def test_bootstrap_ci_brackets_auc(self):
        rng = np.random.RandomState(0)
        n = 200
        labels = np.array([0] * n + [1] * n)
        scores = np.concatenate(
            [rng.standard_normal(n), rng.standard_normal(n) + 2.0]
        )
        clusters = np.array([f"c{i // 4}" for i in range(2 * n)])
        value = auc(scores, labels)
        lo, hi = cluster_bootstrap_auc_ci(scores, labels, clusters, n_boot=200)
        self.assertIsNotNone(lo)
        self.assertLess(lo, value)
        self.assertGreater(hi, value)

    def test_sign_test(self):
        self.assertAlmostEqual(sign_test_p(10, 10), 0.5**10)
        self.assertAlmostEqual(sign_test_p(0, 10), 1.0)
        self.assertIsNone(sign_test_p(0, 0))


if __name__ == "__main__":
    unittest.main()
