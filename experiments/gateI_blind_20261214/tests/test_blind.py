"""Regression checks for posterior-dependent templates and paired controls."""
import unittest
import numpy as np
from experiments.gateI_blind_20261214 import geometry as g, analysis as a


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(81)
        self.old = self.rng.normal(size=(6,70))
        self.b = g.history(self.old)[0]
        self.x = self.rng.normal(size=(4,70))

    def test_projection_invariant_to_old_components(self):
        d, _, _ = g.frame(self.x, self.b)
        same, _, _ = g.frame(self.x + self.rng.normal(size=(4,6)) @ self.old, self.b)
        np.testing.assert_allclose(d, same, atol=1e-12)
        np.testing.assert_allclose(d @ self.b.T, 0., atol=1e-12)
        np.testing.assert_allclose(d @ d.T, np.eye(4), atol=1e-12)

    def test_ordered_projection_vs_qr_subspace(self):
        d, _, _ = g.frame(self.x, self.b)
        q, _ = np.linalg.qr(np.vstack([self.old, self.x]).T)
        np.testing.assert_allclose(d.T@d, q[:,6:]@q[:,6:].T, atol=1e-12)

    def test_small_residuals(self):
        with self.assertRaises(g.Degenerate):
            g.history(self.old[[0,0,2,3,4,5]])
        with self.assertRaises(g.Degenerate):
            g.residual(self.old[0]+1e-8*self.x[0],self.b)
        with self.assertRaises(g.Degenerate):
            g.frame(self.x[[0,1,0,3]],self.b)
        with self.assertRaises(ValueError):
            g.unit(np.array([np.nan,1.]))

    def test_code_isolated_from_midpoint(self):
        m, c = self.x[:2]
        b = np.vstack([self.b,g.residual(m,self.b)[0]])
        np.testing.assert_allclose(g.residual(m+c,b)[0],g.residual(c,b)[0],atol=1e-13)

    def test_random_frames_match_individual_gram_schmidt(self):
        bank = g.bank(0,70,10)
        ref = g.residual(self.x[0],self.b)[0]
        observed = g.controls(bank,self.b,ref)
        expected = np.stack([g.frame(r,self.b)[0] @ ref for r in bank])
        np.testing.assert_allclose(observed,expected,atol=1e-12)
        np.testing.assert_array_equal(bank,g.bank(0,70,10))

    def test_uniform_control_moment(self):
        ref = g.residual(self.x[0],self.b)[0]
        bank = g.bank(1,70,2048)
        s = g.controls(bank,self.b,ref)
        self.assertLess(abs(np.mean(s*s)*64-1.),.06)

    def test_blind_measurement(self):
        z = self.rng.normal(size=(10,16384))
        m,c = self.rng.normal(size=(2,16384))
        banks = [g.bank(j,int(((g.RADIUS>=l)&(g.RADIUS<h)).sum()),3)
                 for j,(l,h) in enumerate(g.BANDS)]
        r = g.measure(z,[m+c,m,c],banks)
        self.assertEqual(np.shape(r["random"]),(3,8))
        self.assertLess(max(d["split_error"] for d in r["diagnostics"]),1e-10)
        with self.assertRaises(ValueError):
            g.measure(z,[m-c,m,c],banks)


class CalibrationTests(unittest.TestCase):
    def test_source_balance(self):
        ids = np.array([1,1,1,2,2,3])
        mask = np.array([1,1,0,1,0,0],bool)
        np.testing.assert_allclose(a.weights(ids,mask), [.25,.25,0,.5,0,0])

    def test_held_out_never_affects_calibration(self):
        x = np.random.default_rng(0).normal(size=(12,4,8))
        ids = np.arange(12)
        normal, forged = ids<6, (ids>=6)&(ids<9)
        before = a.score(x,ids,normal,forged)
        x[-1] += 1000
        after = a.score(x,ids,normal,forged)
        for metric in before:
            np.testing.assert_allclose(before[metric][:-1],after[metric][:-1])
        np.testing.assert_allclose(before["Q"],before["L2"]+before["perpendicular"])

    def test_equal_threshold_and_window(self):
        rows = [dict(uid=i,panel="test",block=0,gate_h=h,amplitude=amp,condition=c,features={})
                for i,h,amp,c in [(1,True,.003,"clean"),(2,True,.003001,"jpeg25"),
                                  (376358,False,.002,"reprompt_sd15"),(237511,True,.003,"reprompt_sd15")]]
        study = a.Study(rows)
        m = a.single(study.evaluate(np.array([[2.],[4.],[0.],[3.]]),np.array([2.])))
        self.assertEqual((m["window_survive"],m["window_loss"],m["stack_loss"]),(0,0,1))
        self.assertEqual((m["rank"],m["source_rank"]),(1.,1.))
