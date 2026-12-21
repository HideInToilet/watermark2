"""Check joint utility bounds against exhaustive individual records."""
import itertools
import unittest
from collections import defaultdict

from experiments.joint_bounds import difference, joint_tables, sign_p, summary


class JointUtility(unittest.TestCase):
    def test_every_configuration_of_three_sources(self):
        n = 3
        states = list(itertools.product((0, 1), (0, 1, 2), (0, 1, 2)))
        truth = defaultdict(set)
        for sample in itertools.product(states, repeat=n):
            clean, jpg, edit = zip(*sample)
            key = (n, sum(clean), sum(v>0 for v in jpg), sum(v==2 for v in jpg),
                   sum(v>0 for v in edit), sum(v==2 for v in edit))
            outcomes = [(bool(c and j==2 and e<2), j>0 and e==0) for c, j, e in sample]
            truth[key].add(tuple(outcomes.count(z) for z in ((True, False), (False, True), (True, True))))
        for key, cases in truth.items():
            self.assertEqual(cases, joint_tables(*key), msg=str(key))

    def test_every_selection_of_completed_edits(self):
        for a in range(8):
            for b in range(8-a):
                signs = [1]*a+[-1]*b+[0]*(7-a-b)
                for s in range(8):
                    vals = list(map(sum, itertools.combinations(signs, s)))
                    self.assertEqual((min(vals), max(vals)), difference(a,b,7,s))

    def test_small_cases(self):
        self.assertEqual(sign_p(3, 0), .25)
        self.assertEqual(sign_p(0, 0), 1.)
        with self.assertRaises(ValueError):
            joint_tables(32, 32, 28, 29, 29, 29)
        with self.assertRaises(ValueError):
            difference(3, 3, 5, 5)

    def test_archived_strata(self):
        for name, lo, hi, need in [('RealisticRecolor',42,52,23),('DiffusionRecolor',9,20,56),
                                   ('DiffusionObjectSwap',24,35,41),('ObjectRemoval',16,27,49)]:
            r=summary(name)
            self.assertEqual((r['net_min'],r['net_max'],r['min_successes']), (lo,hi,need))
            self.assertEqual(r['completion_bounds'][0], (0,0))
            self.assertEqual(r['completion_bounds'][64], (lo,hi))
            self.assertGreater(r['completion_bounds'][need][0],0)
            self.assertLessEqual(r['completion_bounds'][need-1][0],0)


if __name__ == '__main__':
    unittest.main()
