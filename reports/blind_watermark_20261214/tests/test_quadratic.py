"""Numerical and rational checks of conditional second moments on synthetic inputs."""
from fractions import Fraction
import sys
from pathlib import Path
import unittest

import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import quadratic as q
import ridge
import ridge_controls as bank
import explore


def example():
    t=np.random.default_rng(84792).integers(-40,41,(17,3)).astype(float)
    dev=np.arange(17)<9
    y=(np.arange(17)%3==0).astype(float)
    neg=dev&(y==0)
    weights=dev/dev.sum()
    z=q.normalize(t[None,:,:],neg/neg.sum())
    w=np.concatenate([np.ones((1,len(dev),1)),z],axis=2)
    return t,dev,y,neg,weights,w,q.quadratic(z)


class TestConditional(unittest.TestCase):
    def test_kernel_and_rotation(self):
        rng=np.random.default_rng(30982)
        z=rng.normal(size=(2,13,8))
        ortho,_=np.linalg.qr(rng.normal(size=(8,8)))
        expected=(z@z.transpose(0,2,1))**2
        for x in (z,z@ortho):
            f=q.quadratic(x)
            np.testing.assert_allclose(f@f.transpose(0,2,1),expected,atol=1.e-12)

    def test_training_excludes_holdout(self):
        t,dev,y,_,weights,w,phi=example()
        original,loss,diag,*_=q.fit(w,phi,y,dev,weights,d0=1)
        altered=y.copy()
        altered[~dev]=9999.
        other=q.fit(w,phi,altered,dev,weights,d0=1)[0]
        for m in q.MODES:
            np.testing.assert_array_equal(original[m],other[m])
        self.assertEqual(diag["quadratic_rank"],5)
        self.assertEqual(diag["quadratic_nullity"],1)
        self.assertLess(abs(loss["minimum"][0]),1.e-20)
        x=np.hstack((w[0],phi[0]))
        reg=np.diag([0]*4+[diag["ridge_scale"]]*6)
        coef=np.linalg.solve(x.T@(x*weights[:,None])+reg,x.T@(y*weights))
        np.testing.assert_allclose(x@coef,original["ridge"][0],atol=1.e-10)

    def test_integer_solver_with_permutation(self):
        a=[[0,3,2],[1,1,1],[2,4,6]]
        b=[[3,9],[6,4],[7,1]]
        d,x=ridge.solve_int(a,b)
        self.assertEqual(d,abs(round(np.linalg.det(a))))
        self.assertEqual(ridge.product(a,x),[[c*d for c in row] for row in b])
        self.assertEqual(ridge.pivots([[0,2],[0,3],[1,1]])[0],[0,2])

    def test_entire_path_matches_independent_ridge_objective(self):
        t,dev,y,neg,weights,w,phi=example()
        tr=np.flatnonzero(dev).tolist()
        zero=np.flatnonzero(neg).tolist()
        wi=[[1,*map(int,row)] for row in t]
        polys=ridge.polynomial(wi,t.astype(int).tolist(),tr,zero,[len(zero)]*len(zero),
                                [len(tr)]*len(tr),y[dev].astype(int).tolist())
        M=np.hstack((w[0],phi[0]))
        raw,_,diag,*_=q.fit(w,phi,y,dev,weights,d0=1)
        coeff,points=bank.coefficients(w,phi,y,dev,weights)
        for name,v in points.items():
            np.testing.assert_allclose(v,raw[name],atol=1.e-10)
        for a,b in [(0,1),(1,37),(12,7),(23,1),(1,0)]:
            vals=[ridge.evaluate_poly(p,a,b) for p in polys]
            self.assertGreater(vals[0],0)
            predicted=np.array([v/vals[0] for v in vals[1:]])
            if b and a:
                D=np.diag([0]*4+[a/b]*6)
                direct=M@np.linalg.solve(M.T@(weights[:,None]*M)+D,M.T@(weights*y))
            else:
                direct=raw["linear" if not b else "minimum"][0]
            np.testing.assert_allclose(predicted,direct,atol=1.e-10)
            x=a/(a+b*diag["ridge_scale"])
            r=coeff.shape[-1]-1
            bern=np.array([bank.comb(r,i)*x**i*(1-x)**(r-i) for i in range(r+1)])
            read=coeff[0]@bern
            np.testing.assert_allclose(read[:-1]/read[-1],predicted,atol=1.e-10)

    def test_strict_comparisons_and_interior_solution(self):
        p=[[1,1],[1,-1],[-1,1],[0,0]]
        out=ridge.solve_loss(p,[0,1],[2])
        self.assertEqual(out["minimum"],1)
        self.assertEqual(sum(Fraction(1,2**v["depth"]) for v in out["cover"]),1)
        p=[[1,1],[1,-2],[-2,1],[0,0],[0,0]]
        out=ridge.solve_loss(p,[0,1],[2])
        self.assertEqual(out["minimum"],0)
        self.assertEqual(out["lambda_pair"],[1,1])
        self.assertFalse(ridge.fixed_obstruction(p,[0,1],[2],[3])["feasible"])
        numeric=bank.frontier(np.array(p[1:]+p[:1],float),np.array([0,1]),np.array([2]),np.array([3]))
        self.assertFalse(numeric["resolved"])
        p[4]=[-1,-1]
        self.assertFalse(ridge.fixed_obstruction(p,[0,1],[2],[3])["feasible"])
        p[1]=[1,-4]
        p[2]=[-4,1]
        self.assertTrue(ridge.fixed_obstruction(p,[0,1],[2],[3])["feasible"])

    def test_coordinate_scales_and_source_balance(self):
        uid=np.array([1,1,1,1,2,2,2,3])
        fake=np.array([False,False,False,True,False,False,True,False])
        w=q.balance(uid,fake,np.ones(8,bool))
        for i in range(1,4):
            self.assertAlmostEqual(w[(uid==i)&~fake].sum(),1/6)
        self.assertAlmostEqual(w[fake].sum(),.5)
        self.assertEqual(ridge.scaled([[1.,.125],[-1.,.5]]),[[1,1],[-1,4]])

    def test_dct_oracle_and_calibration(self):
        part=explore.dct_panel()
        dev=[r for r in part["rows"] if r["s"]=="dev"]
        test=[r for r in part["rows"] if r["s"]!="dev"]
        normal=[r for r in test if not r["c"].startswith("reprompt")]
        bad=[r for r in test if r not in normal]
        def count(w,reference):
            score=lambda r:r["l"]*w+(1-w)*r["q"]
            t=max(map(score,reference))
            return sum(score(r)>t for r in normal),sum(score(r)<=t for r in bad)
        self.assertEqual(count(part["w"],dev),(1,1))
        self.assertEqual(count(part["example"],normal),(0,0))
        self.assertEqual(count(part["example"],dev),(0,1))
        self.assertTrue(part["edges"][0]<part["example"]<part["edges"][1])
