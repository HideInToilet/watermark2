"""Algebraic and finite-bank checks independent of the measured blind trajectories."""
from pathlib import Path
import sys
import unittest
from fractions import Fraction as R
import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import axis,subspace,tables


class TestGeometry(unittest.TestCase):
    def test_pair_optimum_and_orthogonal_limit(self):
        rng=np.random.default_rng(1203)
        directions=rng.standard_normal((110,8))
        directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        examples=[(np.eye(8)[0],np.eye(8)[1]),(np.eye(8)[0],-np.eye(8)[0])]
        for _ in range(60):
            examples.append(tuple(rng.standard_normal((2,8))))
        for a,b in examples:
            A,B,C=a@a,b@b,a@b
            m=(A*B-C*C)/(A+B+2*abs(C))
            w=a+(1 if C>=0 else -1)*b
            self.assertAlmostEqual(A-(a@w)**2/(w@w),m)
            self.assertAlmostEqual(B-(b@w)**2/(w@w),m)
            self.assertTrue(np.all(np.maximum(A-(directions@a)**2,B-(directions@b)**2)>=m-1e-12))

    def test_exact_pivots(self):
        eps=R(1,10**65)
        self.assertTrue(axis.positive_definite([[R(1),R(1)],[R(1),1+eps]]))
        self.assertFalse(axis.positive_definite([[R(1),R(1)],[R(1),1-eps]]))
        self.assertFalse(axis.positive_definite([[R(1),R(1)],[R(1),R(1)]]))
        with self.assertRaises(ValueError):
            axis.positive_definite([[R(1),R(1)],[R(0),R(1)]])

    def test_axis_sufficient_and_necessary(self):
        # Two perpendicular unit targets, one point inside the bound,
        # and a normal far from the plane.
        e=[[R(int(i==j)) for i in range(8)] for j in range(8)]
        a={(1,"clean"):[x/2 for x in e[1]],(2,"clean"):[3*x for x in e[4]]}
        rows=dict(a)
        rows.update(zip(axis.GOALS[1:],e[:2]))
        d=axis.proof(rows,[R(1)]*8,[R(1)]*8,list(a),"original",False)
        self.assertEqual(d["universal_pair_bound"],.5)
        self.assertEqual(d["min_loss"],1)
        self.assertGreater(d["witness_normal_next"],d["witness_target_max"])

    def test_subspace_and_held_labels(self):
        a=np.random.default_rng(503).normal(size=(12,6,8))
        mask=np.arange(len(a))<3
        values,_=subspace.solve(a,mask)
        self.assertTrue(np.all(values["rank1"]+1e-10>=values["rank2"]))
        self.assertTrue(np.all(values["rank2"]+1e-10>=values["rank3"]))
        self.assertLess(values["rank3"][:3].max(),1e-10)
        a[-1]=10000.
        changed,_=subspace.solve(a,mask)
        for k,t in values.items():
            np.testing.assert_allclose(t[:-1],changed[k][:-1])

    def test_source_upper(self):
        self.assertIsNone(tables.one_sided(0,0))
        self.assertEqual(tables.one_sided(3,3),1.)
        self.assertAlmostEqual(tables.one_sided(0,8),1-.05**(1/8))
        self.assertLess(tables.one_sided(0,299),.01)
        self.assertGreater(tables.one_sided(0,298),.01)
