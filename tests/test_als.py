"""Regression tests for ALS. No external data required."""
import math
import unittest

import numpy as np

from als import ALS


class TestALS(unittest.TestCase):
    def test_disk(self):
        a = ALS([[0.5, 0.5]], k=1, rho=0.25, nodes=127)
        lo, hi = a.bounds()
        exact = 1 - math.pi / 16
        self.assertLessEqual(lo, exact)
        self.assertLessEqual(exact, hi)
        g = a.estimate(lines=4096, seed=42)
        self.assertAlmostEqual(g, exact, delta=0.001)
        self.assertEqual(g, a.estimate(lines=4096, seed=42))
        error = a.spatial_error()
        self.assertLessEqual(0.0, error['delta'])
        self.assertLessEqual(error['delta'], hi - lo + 1e-12)
        self.assertAlmostEqual(error['iou_lower'], lo / (lo + error['delta']))
        self.assertAlmostEqual(sum(w['mass'] for w in a.witnesses()), lo)
        self.assertEqual(a.predict([[0.5, 0.5], [0, 0]]).tolist(), [False, True])

    def test_exact_radius_and_duplicate_observations(self):
        x = [[0.5, 0.5], [0.5, 0.5]]
        a = ALS(x, k=2, rho=0.25, nodes=63)
        q = [[0.5, 0.5], [0.5, 0.75], [0.5, 0.75001]]
        self.assertEqual(a.predict(q, verify=True).tolist(), [False, False, True])

    def test_multi_box_and_periodic_distance(self):
        roots = [[[0, 0], [0.25, 1]], [[0.75, 0], [1, 1]]]
        a = ALS([[0.01, 0.5]], boxes=roots, k=1, rho=0.1, periodic=[0], nodes=62)
        self.assertEqual(a.predict([[0.99, 0.5], [0.8, 0.5]], True).tolist(), [False, True])
        self.assertAlmostEqual(a.estimate(8192, 42), 1 - 0.02 * math.pi, delta=0.001)
        with self.assertRaises(ValueError):
            a.predict([[0.5, 0.5]])

    def test_complete_and_empty(self):
        for x, expected in [(np.empty((0, 2)), 1), ([[0.5, 0.5]], 0)]:
            a = ALS(x, k=1, rho=1.0, nodes=3)
            self.assertEqual(a.bounds(), (expected, expected))
            self.assertEqual(a.estimate(), expected)
            self.assertEqual(a.spatial_error(), {'delta': 0.0, 'iou_lower': 1.0})

    def test_verified_labels_match_direct_counts(self):
        rng = np.random.default_rng(123)
        for d, periodic, radius in [(2, (), 0.14), (2, (0,), 0.13),
                                     (4, (), 0.37), (4, (0, 2, 3), 0.30)]:
            with self.subTest(d=d, periodic=periodic):
                x = rng.random((64, d))
                q = rng.random((2000, d))
                a = ALS(x, k=3, rho=radius, nodes=255, periodic=periodic)
                delta = np.abs(q[:, None] - x)
                for axis in periodic:
                    delta[..., axis] = np.minimum(delta[..., axis], 1 - delta[..., axis])
                expected = ((delta**2).sum(axis=2) <= radius**2).sum(axis=1) < 3
                np.testing.assert_array_equal(a.predict(q, verify=True), expected)

    def test_reject_bad_inputs(self):
        for params in [dict(k=0), dict(rho=0), dict(periodic=[2]), dict(nodes=False),
                       dict(boxes=[[[0, 0], [0.7, 1]], [[0.6, 0], [1, 1]]])]:
            with self.assertRaises(ValueError):
                ALS([[0.5, 0.5]], **(dict(k=1, rho=0.2) | params))
        with self.assertRaises(ValueError):
            ALS([[0.1, float('nan')]], k=1, rho=0.2)


if __name__ == '__main__':
    unittest.main()
