import unittest
from collections import defaultdict
from itertools import product

from experiments.external_bounds import compare, envelope, identified, report


class TestExternalBounds(unittest.TestCase):
    def test_joint_extrema(self):
        for n in range(1, 6):
            observations = defaultdict(set)
            full = (1 << n) - 1
            for c, q, v in product(range(1 << n), repeat=3):
                correct = (c & ((q ^ v) & full)).bit_count()
                observations[c.bit_count(), q.bit_count(), v.bit_count()].add(correct)
            for key, values in observations.items():
                self.assertEqual(identified(n, *key), (min(values), max(values)))
            for c, q, k in product(range(n+1), repeat=3):
                vals = set.union(*(observations[c, q, j] for j in range(k, n+1)))
                self.assertEqual(envelope(n, c, q, k), (min(vals), max(vals)))

    def test_endpoints(self):
        for c, q in product(range(33), repeat=2):
            self.assertEqual(envelope(32, c, q, 32), (max(0, c-q), min(c, 32-q)))
            self.assertEqual(envelope(32, c, q, 0), (0, c))

    def test_invalid(self):
        for args in [(0, 0, 0, 0), (8, -1, 1, 0), (8, 2, 1.2, 0),
                     (8, 2, 0, 9), (8, 2, False, 1), (None, 1, 1, 1)]:
            with self.assertRaises(ValueError):
                envelope(*args)

    def test_archive(self):
        table, details = report()
        self.assertEqual((len(table), len(details)), (8, 264))
        values = [(v["gain_min"], v["gain_max"]) for v in table]
        self.assertEqual(values, [(22,28), (26,28), (2,8), (8,10), (-5,1), (7,9), (2,8), (10,12)])
        for row in table:
            grid = list(compare(row["n"], (row["claim_clean"], row["claim_accept"]),
                                (row["ref_clean"], row["ref_accept"])))
            self.assertTrue(all(i["gain_min"] <= j["gain_min"] and
                                i["gain_max"] >= j["gain_max"] for i,j in zip(grid,grid[1:])))


if __name__ == "__main__":
    unittest.main()
