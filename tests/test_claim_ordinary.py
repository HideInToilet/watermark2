"""Check finite-source bounds against independently enumerated miss sets."""
import itertools
import unittest

from experiments.claim_ordinary import add_condition, study


class OrdinaryBoundsTests(unittest.TestCase):
    def test_all_finite_allocations(self):
        for n in range(1, 7):
            pool = set(range(n))
            for a, b, c in itertools.product(range(n + 1), repeat=3):
                if a + b + c > n:
                    continue
                full = set(range(a+c))
                glob = set(range(a, a+b+c))
                for keep in range(n+1):
                    expected = set()
                    for seq in itertools.combinations(pool, keep):
                        new = full.intersection(seq)
                        expected.add((len(new-glob), len(glob-new), len(glob & new)))
                    self.assertEqual(add_condition({(a,b,c)},n,n,keep), expected)

    def test_invalid(self):
        for bad in (({(1,1,0)},1,1,1), ({(1,0,0)},3,2,2), (set(),3,3,1),
                    ({(1,0,0)},3,3,-1), ({(-1,1,0)},3,3,2)):
            with self.assertRaises(ValueError):
                add_condition(*bad)

    def test_published_counts(self):
        results = study()
        self.assertEqual(results["ordinary"],
                         dict(n=320, g_pass=319, full_pass=300, exact_l32=316, extra=19,
                              exact_among_extra_at_least=15, conflicts_among_extra=(6,7)))
        self.assertEqual({t:v["gain"] for t,v in results["five_ordinary_and_refuse"].items()},
                         {"RealisticRecolor":(33,52), "DiffusionRecolor":(0,20),
                          "DiffusionObjectSwap":(15,35), "ObjectRemoval":(7,27)})


if __name__ == "__main__":
    unittest.main()
