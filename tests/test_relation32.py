"""Invariants for the 30-bit statement index and two transport parity bits."""
import random
import unittest

import numpy as np

from claimbind.relation32 import (
    CAPACITY, INVERSE, LOCAL, N, OBJECTS, RELATIONS,
    Claim, Statement, atom, from_metadata, pack, rank, unpack, unrank, unrank_atom,
)
from claimbind.relation_verify import directions
from claimbind.schema import CLASSES


class StatementTest(unittest.TestCase):
    def test_capacity_and_alphabet(self):
        self.assertEqual((len(OBJECTS), len(LOCAL), N), (81, 250, 20250))
        self.assertTrue(set(CLASSES) <= set(OBJECTS))
        self.assertEqual(CAPACITY, 1025125876)
        self.assertLess(CAPACITY, 1 << 30)
        for i in range(N):
            c = unrank_atom(i)
            self.assertEqual(atom(c), i)
            self.assertEqual(unrank(1+i), Statement((c,)))

    def test_triangular_boundaries(self):
        for j in range(1, N):
            for i in (0, j-1):
                s = Statement((unrank_atom(i), unrank_atom(j)))
                v = rank(s)
                self.assertEqual(unrank(v), s)
                self.assertEqual(v, 1 + N + 5 * (j * (j-1) // 2 + i))

    def test_pair_symmetry(self):
        rng = random.Random(20261221)
        for _ in range(2500):
            a, b = (unrank_atom(i) for i in rng.sample(range(N), 2))
            r = rng.choice(RELATIONS)
            if a.cls == b.cls or "count" in (a.kind, b.kind):
                r = "none"
            left, right = Statement((a,b), r), Statement((b,a), INVERSE[r])
            v = pack(left)
            self.assertEqual(v.shape, (32,))
            self.assertEqual(v.dtype, np.uint8)
            self.assertTrue(np.array_equal(v, pack(right)))
            self.assertEqual(unpack(v), left.canonical())
            self.assertEqual(rank(unpack(v)), rank(left))

    def test_direction_semantics(self):
        a, b = Claim("laptop","presence",None), Claim("cow","presence",None)
        x = from_metadata({"include":[{"class":"cow","count":1},
                                      {"class":"laptop","count":1,"position":["left of",0]}]})
        self.assertEqual(x, Statement((a,b),"left of").canonical())
        self.assertEqual(rank(x), rank(Statement((b,a),"right of")))
        self.assertNotEqual(rank(x), rank(Statement((a,b),"right of")))
        left, right = (0,0,10,10), (25,0,35,10)
        self.assertEqual(directions(left,right), {"left of"})
        self.assertEqual(directions(right,left), {"right of"})
        self.assertEqual(directions(left,left), set())
        self.assertEqual(directions((1,1,4,4),(1,9,4,12)), {"above"})
        self.assertEqual(directions((1,9,4,12),(1,1,4,4)), {"below"})
        with self.assertRaises(ValueError):
            directions((1,1,0,0),left)

    def test_parity_and_reserved_states(self):
        x = pack(Statement((Claim("train","color","green",4),)))
        for i in range(32):
            bad = x.copy()
            bad[i] ^= 1
            with self.assertRaises(ValueError):
                unpack(bad)
        for bad in ([0]*32, [1]*32, [0]*31, [2]*32, [0.5]*32):
            with self.assertRaises(ValueError):
                unpack(bad)
        for v in (-1, 0, CAPACITY, 1 << 30, True):
            with self.assertRaises(ValueError):
                unrank(v)

    def test_invalid_inputs(self):
        c = Claim("train","color","green",4)
        for s in (Statement(()), Statement((c,c)), Statement((c,),"above"),
                  Statement((c,c,c)), Statement((Claim("alien","color","red"),)),
                  Statement((Claim("cake","count",2),c),"below"),
                  Statement((Claim("cake","count",2.0),)),
                  Statement((Claim("cake","color","lime"),)),
                  Statement((Claim("cake","color","red",16),)),
                  Statement((c, Claim("train","color","red")),"right of")):
            with self.assertRaises(ValueError):
                pack(s)
        with self.assertRaises(ValueError):
            from_metadata({"include":[{"class":"cat","count":3,"color":"blue"}]})
        with self.assertRaises(ValueError):
            from_metadata({"include":[{"class":"cat","count":2}]})


if __name__ == "__main__":
    unittest.main()
