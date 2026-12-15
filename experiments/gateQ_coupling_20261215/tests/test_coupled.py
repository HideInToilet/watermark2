"""Algebra checks with synthetic numerical matrices and no model calls."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from coupled import coupling,shrink,attribution


class CoupledChecks(unittest.TestCase):
    def test_normalized_correlations_for_identical_spaces(self):
        # All projections share the space, so the true covariance is exactly a dot product.
        for q in [4,12,4885,4901]:
            for k in range(4):
                c=coupling(q,k)
                self.assertGreater(c,0.)
                self.assertLess(c,1.)
                self.assertLess(c,(q-k)/q)
                self.assertGreater(c,(q-k-1)/q)
        self.assertAlmostEqual(coupling(1,0),2/np.pi)
        self.assertGreater(coupling(4901,3),coupling(4885,3))

    def test_ridge_order_invariance(self):
        rng=np.random.default_rng(170)
        a=rng.standard_normal((50,4))*np.array([1.,.5,.01,1e-5])
        r=rng.standard_normal(50)
        for lam in (0.,2**-22,3.,np.inf):
            d,t=np.linalg.qr(a)
            v,tr=shrink(t,lam)
            x=d.T@r
            actual=x@v@x
            for b in (a[:,::-1],a@np.linalg.qr(rng.standard_normal((4,4)))[0]):
                d2,t2=np.linalg.qr(b)
                w,_=shrink(t2,lam)
                y=d2.T@r
                self.assertAlmostEqual(actual,y@w@y,places=8)
            if np.isinf(lam):
                expected=np.linalg.norm(a.T@r)**2/np.sum(a*a)
            else:
                expected=r@a@np.linalg.solve(a.T@a+lam*np.eye(4),a.T@r)/tr
            self.assertAlmostEqual(actual,expected,places=9)

    def test_gamma_is_the_linear_coefficient(self):
        rng=np.random.default_rng(428)
        q=8
        g=rng.normal(size=(50000,q,3))
        basis,top=np.linalg.qr(g)
        basis*=np.sign(np.diagonal(top,axis1=1,axis2=2))[:,None,:]
        z=np.sqrt(q)*basis[:,0,:]
        linear=np.mean(z*g[:,0,:],axis=0)
        np.testing.assert_allclose(linear,[np.sqrt(coupling(q,k)) for k in range(3)],atol=.02,rtol=0)

    def test_crossed_effects(self):
        a=np.arange(5,dtype=float)
        x=a[:,None,None]+np.array([[0.,0.],[2.,2.]])
        self.assertAlmostEqual(attribution(x,1)["symmetric_reference"],0.)
        self.assertAlmostEqual(attribution(x.transpose(0,2,1),1)["symmetric_reference"],1.)
        y=a[:,None,None]+np.array([[0.,0.],[0.,1.]])
        self.assertAlmostEqual(attribution(y,1)["symmetric_reference"],.5)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            shrink(np.zeros((4,4)),1.)
        with self.assertRaises(ValueError):
            shrink(np.diag([1.,1.,1.,0.]),0.)
        w,tr=shrink(np.diag([0.,0.,0.,1.]),1.)
        self.assertAlmostEqual(float(tr),.5)
        np.testing.assert_allclose(w,np.diag([0.,0.,0.,1.]))
