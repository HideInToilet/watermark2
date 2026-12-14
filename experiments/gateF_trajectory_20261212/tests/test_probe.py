"""Synthetic arrays and archived decision checks only."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import evaluate as e
import panel
import probe as p
import schedule
import supplement
import transfer
import veto


class TestProbe(unittest.TestCase):
    def test_schedule(self):
        jobs = [job for i in range(4) for job in schedule.scheduled(i)]
        self.assertEqual(len({j[:3] for j in jobs}), 270)
        self.assertEqual(sum(len(j[3]) for j in jobs), 4180)
        extra = [job for i in range(4) for job in transfer.jobs(i)]
        self.assertEqual(len({j[:3] for j in extra}), 201)
        self.assertEqual(sum(len(j[3]) for j in extra), 3250)
        for slots in ((0, 1), (2, 3)):
            self.assertEqual([k for i in slots for a, b in panel.batches(i) for k in range(a,b)], list(range(1000)))

    def test_pins(self):
        self.assertEqual(p.digest(HERE / "probe.py"), schedule.PIN)
        self.assertEqual(p.digest(HERE / "panel.py"), transfer.PIN)
        self.assertEqual(p.digest(HERE / "frozen.json"), panel.FROZEN)

    def test_projection(self):
        rng = np.random.default_rng(561)
        x = rng.normal(size=(6, 4 * 64**2))
        k = rng.normal(size=x.shape[1])
        got = np.array(p.profile(x, k))
        np.testing.assert_allclose(got[:, :16], np.array(p.profile(2*x, 3*k))[:, :16], atol=1e-8)
        radius = np.tile(np.hypot(*np.indices((64,64))).ravel(), 4)
        for j, (lo, hi) in enumerate(zip(p.BANDS, p.BANDS[1:])):
            use = (radius >= lo) & (radius < hi)
            end = x[-1, use]
            def resid(v):
                r = v[use] - end * (end @ v[use]) / (end @ end)
                return r / np.linalg.norm(r)
            self.assertAlmostEqual(got[j,11], resid(k) @ resid(x[0]), places=7)
        self.assertTrue(np.isfinite(p.profile(np.zeros_like(x), k)).all())

    def test_blind_failure(self):
        class Mock:
            @staticmethod
            def verify_sample_blind(*args, **kwargs):
                return dict(invalid_input=False, sign_detected=False, ecc_decoded=False, veto_triggered=False)
        r = p.features(Mock, None, None, None, np.zeros((6,4,64,64)), None)
        self.assertFalse(r["eligible"])
        self.assertNotIn("profile", r)
        self.assertEqual(supplement.predict(r, {}), {})

    def test_ties(self):
        self.assertEqual(e.threshold([0.2, 0.5, 0.2, -np.inf], 2), 0.2)
        with self.assertRaises(ValueError):
            e.threshold([1, -np.inf], 2)

    def test_blocks(self):
        self.assertEqual(e.exact_interval([2]*8), (2,2))
        self.assertEqual(e.exact_interval([-1,-1,-1,-1,1,1,1,1]), (-0.75, 0.75))
        with self.assertRaises(ValueError):
            e.exact_interval([2])

    def test_veto(self):
        z = np.zeros((7,22))
        z[1:6,11] = -0.2
        z[0,5], z[3:6,5] = 0.7, 0.8
        self.assertAlmostEqual(veto.stats(z)["joint"], -0.3)
        rows = [dict(eligible=True, profile=z)] * 126 + [dict(eligible=False)] * 2
        ledger = [dict(post_pc_accept=(i % 2 == 0)) for i in range(128)]
        cuts = veto.thresholds(rows[:50])
        m = veto.paired(rows, ledger, cuts)
        self.assertEqual(int(m["joint"].sum()), 63)
        for v in m.values():
            self.assertFalse((v & ~m["base"]).any())
        with self.assertRaises(ValueError):
            veto.thresholds([dict(eligible=False)] * 50)


if __name__ == "__main__":
    unittest.main()
