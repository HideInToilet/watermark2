"""Analytic normal moments, sensitivity and sparse-template contracts."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import moments as m
import slots196 as s


class Score(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(99).standard_normal((15,6,4))
        self.w = np.r_[np.full(10,.1),np.zeros(5)]

    def test_matches_formula(self):
        x,w = self.x,self.w
        out=m.moments(x,w,2041)
        for j in range(x.shape[1]):
            a=x[:,j]
            mu=w@a
            cov=(np.eye(4)+((a-mu)*w[:,None]).T@(a-mu))/2
            inv=np.linalg.inv(cov)
            for i,y in enumerate(a):
                t=((y-mu)@inv@(y-mu)-y@y+np.linalg.slogdet(cov)[1])/2
                self.assertAlmostEqual(out["T"][i,j],t)
                self.assertAlmostEqual(out["quadratic"][i,j],y@(inv-np.eye(4))@y/2)

    def test_no_test_fitting(self):
        a=m.scores(self.x,self.w,[2041])
        y=self.x.copy()
        y[10:]+=2
        b=m.scores(y,self.w,[2041])
        for tag,z in a.items():
            np.testing.assert_allclose(z[:10],b[tag][:10],atol=1e-11)

    def test_orthogonal_change_of_coordinates(self):
        qs=np.linalg.qr(np.random.default_rng(77).standard_normal((4,4)))[0]
        a=m.moments(self.x,self.w,2041)
        b=m.moments(self.x@qs,self.w,2041)
        for tag in ("T","sphere","quadratic","linear","Q"):
            np.testing.assert_allclose(a[tag],b[tag],atol=1e-11)

    def test_unused_pixels_have_no_effect(self):
        rng=np.random.default_rng(51)
        active=np.arange(2048)
        a=rng.normal(size=(10,4096))
        b=a.copy()
        b[:,2048:]=rng.normal(size=(10,2048))
        mid,code=rng.normal(size=(2,2048))
        raw=rng.normal(size=(3,4,4096))
        x,y=[s.read(t,active,mid,code,raw) for t in (a,b)]
        self.assertEqual(x,y)
        self.assertEqual(x["q"],2041)


if __name__=="__main__":
    unittest.main()
