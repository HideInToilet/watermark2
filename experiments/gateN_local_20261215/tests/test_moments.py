from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import local_moments as lm


class Moments(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261212)
        self.b = np.linalg.qr(rng.normal(size=(37,6)))[0].T
        self.w = rng.normal(size=37)

    def test_exact_scale(self):
        b,w = self.b,self.w
        p = np.eye(37)-b.T@b
        q,m,v = lm.weighted_scale(b,w)
        a = p@np.diag(w)@p
        self.assertEqual(q,31)
        self.assertAlmostEqual(m,np.trace(a)/q)
        c = a-m*p
        self.assertAlmostEqual(v,2*np.sum(c*c)/(q*(q+2)))
        with self.assertRaises(ValueError):
            lm.weighted_scale(b,np.zeros(37))

    def test_matches_rotation(self):
        b,w = self.b,self.w
        d = lm.project(lm.bank(37,10,4),b)
        self.assertLess(abs(d @ b.T).max(),1e-12)
        self.assertLess(abs(d@d.transpose(0,2,1)-np.eye(4)).max(),1e-12)
        u = lm.forms(d,b,w)
        np.testing.assert_allclose(u,lm.forms(d,b,4*w+3),atol=1e-12)
        np.testing.assert_allclose(-u,lm.forms(d,b,-w),atol=1e-12)
        self.assertGreater(np.max(abs(u[0]-u[1])),.2)

    def test_null_covariance(self):
        d = lm.project(lm.bank(37,11,10000),self.b)
        u = lm.forms(d,self.b,self.w)
        self.assertLess(abs(u.mean(0)).max(),.05)
        self.assertLess(abs(np.cov(u.T)-np.eye(10)).max(),.06)


if __name__=="__main__":
    unittest.main()
