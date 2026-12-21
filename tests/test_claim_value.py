"""Check local-claim accounting independently by enumerating small cohorts."""
import itertools
import json
import unittest
from collections import defaultdict

from experiments.claim_bounds import DATA, CONDITIONS
from experiments import claim_value as v


def item(i, a, b, c, grade="unknown"):
    # 0 neither passes, 1 global only, 2 both pass.
    seq = [str(t) for value in (a, b, c) for t in (int(value > 0), int(value == 2))]
    return dict(zip(v.COLUMNS, (str(i), *seq, grade), strict=True))


class ValueTests(unittest.TestCase):
    def test_enumerate_intersections_and_truth_assignments(self):
        for n in (1, 2, 3):
            possible = defaultdict(set)
            bounds = defaultdict(set)
            for rows in itertools.combinations_with_replacement(
                    itertools.product((1, 2), range(3), range(3)), n):
                c = sum(z[0] == 2 for z in rows)
                g = sum(z[1] >= 1 for z in rows)
                f = sum(z[1] == 2 for z in rows)
                eg = sum(z[2] >= 1 for z in rows)
                ef = sum(z[2] == 2 for z in rows)
                x = sum(a == b == 2 and q == 1 for a, b, q in rows)
                b = sum(j > 0 and (a < 2 or j < 2) for a, j, q in rows)
                y = sum(j > 0 and (a < 2 or j < 2) and q == 0 for a, j, q in rows)
                possible[c, g, f, eg, ef].add((x, b, y))
                for truth in itertools.product([0, 1], repeat=n):
                    delta = 0
                    for (a, j, q), violated in zip(rows, truth, strict=True):
                        full = (a == j == 2 and (q == 2) != bool(violated))
                        global_only = (j > 0 and (q > 0) != bool(violated))
                        delta += int(full) - int(global_only)
                    bounds[x, b, y, sum(truth)].add(delta)
            for args, seen in possible.items():
                self.assertEqual(v.pattern_counts(n, *args), seen)
            for args, seen in bounds.items():
                self.assertEqual(v.semantic_bound(n, *args), (min(seen), max(seen)))

    def test_conflict_counts(self):
        for n in range(1, 7):
            for g in range(n + 1):
                for f in range(g + 1):
                    d = g-f
                    for q in range(n-f+1):
                        for x in range(d+1):
                            z = [(len(set(s) & set(range(d))), len(set(s) & set(range(x))))
                                 for s in itertools.combinations(range(n-f), q)]
                            self.assertEqual(v.conflict(n, g, f, q, x),
                                (min(a for a, b in z), max(a for a, b in z),
                                 min(b for a, b in z), max(b for a, b in z)))

    def test_archive_outcomes(self):
        expected = [(51,51,40,51,52,60,44),(15,18,4,18,19,30,60),
                    (16,23,5,23,34,45,53),(0,16,0,16,26,37,57)]
        obj = json.loads((DATA/"claimbind_v6_diffusion_sota_summary.json").read_bytes())
        for task, pattern in zip(CONDITIONS, expected, strict=True):
            summary = v.study(task)
            self.assertEqual(summary["contradicted"], obj["claimbind_test64"][task]["contradicted"])
            cells = ("with_conflict_min", "with_conflict_max", "kept_conflict_min",
                     "kept_conflict_max", "informative_min", "informative_max", "min_violations")
            self.assertEqual(tuple(summary[k] for k in cells), pattern)
            grid = summary["semantic_bounds"]
            self.assertEqual(len(grid), 65)
            self.assertLessEqual(grid[pattern[-1] - 1][0], 0)
            self.assertTrue(all(lo > 0 for lo, hi in grid[pattern[-1]:]))
            self.assertEqual(min(lo for lo, hi in grid), summary["net_min"])
            self.assertEqual(max(hi for lo, hi in grid), summary["net_max"])

    def test_unresolved_rows_equal_extrema_over_completions(self):
        rows = [item(i, *z) for i, z in enumerate(
            [(2,2,1),(2,1,1),(2,2,2),(1,2,0),(2,0,1),(2,2,0)])]
        partial = v.adjudicate(rows)
        self.assertEqual(partial["unknown_informative"], 3)
        self.assertEqual((partial["net_min"], partial["net_max"]), (-3,1))
        pairs = [dict(z) for z in rows]
        actual = set()
        for truth in itertools.product(v.TRUTH[:2], repeat=len(rows)):
            for z, t in zip(pairs, truth, strict=True):
                z["truth"] = t
            s = v.adjudicate(pairs)
            self.assertEqual(s["net_min"], s["net_max"])
            actual.add(s["net_min"])
        self.assertEqual((min(actual), max(actual)), (-3,1))

    def test_unevaluable_and_inconsistent_rows(self):
        z = item(3, 1, 2, 1)
        for errors in ([], [z,z], [dict(z,truth="attempted")], [dict(z,global_clean="Y")],
                       [dict(z,global_query="0",full_query="1")], [dict(z,source=" ")]):
            with self.assertRaises(ValueError):
                v.adjudicate(errors)
        for values in ((4,2,3,1,4,5),(4,1,0,2,2,1),(4,1,1,1,0,True)):
            with self.assertRaises(ValueError):
                v.pattern_counts(*values)


if __name__ == "__main__":
    unittest.main()
