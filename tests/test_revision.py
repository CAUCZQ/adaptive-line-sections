import unittest
import numpy as np
from als import ALS, CoverageLoss, load_case, load_revision


class TestRevision(unittest.TestCase):
    def test_shared_count(self):
        data = [[0.5, 0.5], [0.15, 0.5], [0.85, 0.5]]
        m = CoverageLoss(data, [0, 1, 2], k=1, rho=0.10, nodes=511)
        np.testing.assert_array_equal(m.predict(data), [0, 1, 0])
        low, high = m.bounds()
        self.assertLessEqual(float(low), np.pi/100)
        self.assertGreaterEqual(float(high), np.pi/100)

    def test_real_revision(self):
        x, tags, cfg = load_revision("causal_0_00_axis_5_replace")
        m = CoverageLoss(x, tags, **cfg)
        q = np.random.default_rng(8).random((128,4))
        count = (np.square(q[:, None, :] - x).sum(2) <= cfg["rho"]**2)
        lost = (count[:,tags != 2].sum(1) >= cfg["k"]) & (count[:,tags != 1].sum(1) < cfg["k"])
        np.testing.assert_array_equal(m.predict(q), lost)
        self.assertTrue(np.isin(m.predict(q, False), [-1,0,1]).all())

    def test_encoded_maps(self):
        x, cfg = load_case("tless_15_00_natural")
        for bits in (16,32):
            a = ALS(x, bits=bits, **cfg)
            self.assertTrue(0 <= a.audit()["delta_hi"] <= 1)
            self.assertFalse(a.predict(x, True).all())
            lo, hi = a.bounds()
            self.assertTrue(lo <= a.estimate() <= hi)
