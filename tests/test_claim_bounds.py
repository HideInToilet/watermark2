"""Verify endpoint attainability with finite sets, including incomplete edits."""
import itertools
import unittest

from experiments.claim_bounds import bounds, evidence, minimum_completed


class BoundsTests(unittest.TestCase):
    def test_sharp(self):
        for n in range(1, 5):
            universe = list(range(1 << n))
            observed = {}
            for a, b, c in itertools.product(universe, repeat=3):
                k = (a.bit_count(), b.bit_count(), c.bit_count())
                observed.setdefault(k, set()).add((a & b & c).bit_count())
            for sizes, possible in observed.items():
                self.assertEqual((min(possible), max(possible)), bounds(n, *sizes))

    def test_edit_targets(self):
        source = list(evidence())
        self.assertEqual(len(source), 4)
        for _, n, extra, clean in source:
            need = minimum_completed(n, extra, clean)
            self.assertEqual(bounds(n, extra, clean, need - 1)[0], 0)
            self.assertEqual(bounds(n, extra, clean, need)[0], 1)
        self.assertIsNone(minimum_completed(64, 1, 61))

    def test_invalid(self):
        for bad in (-1, 65, 1.5):
            with self.assertRaises(ValueError):
                bounds(64, 20, 61, bad)


if __name__ == "__main__":
    unittest.main()
