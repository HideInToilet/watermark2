import hashlib
import itertools
import json
from pathlib import Path
import unittest

import numpy as np

from experiments import public_analysis as stats


class PublicProbes(unittest.TestCase):
    def test_signs(self):
        for d in ([0]*6, [3, 9, -3, 0], [5, -5, 1, -2], [13, 3, 5, 6, 2]):
            k = sum(abs(sum(x*s for x,s in zip(d, mask))) >= abs(sum(d))
                    for mask in itertools.product((-1, 1), repeat=len(d)))
            self.assertEqual(stats.exact(d), k/2**len(d))

    def test_pairs(self):
        y = np.array([1, 1, 0, 1, 1, 0])
        a = np.array([1, 1, 1, 1, 1, 1])
        b = np.array([1, 1, 0, 1, 0, 0])
        paired = stats.compare(y, b, a, np.repeat(np.arange(2), 3))
        self.assertEqual(paired["photos"], 2)
        self.assertEqual(paired["change"], .375)
        self.assertEqual(paired["ci95"], [.25, .50])
        self.assertEqual(paired["p"], .50)
        self.assertEqual(stats.accuracy(y, b)["balanced"]-stats.accuracy(y, a)["balanced"], .375)

    def test_not_confirmed(self):
        row = dict(zip(stats.COLUMNS, ("random","1","a"*64,"0","INCONCLUSIVE","","","","NA","1")))
        self.assertEqual(stats.decode(row)["pred"], dict(whole=True, objects=False, top3=False))
        with self.assertRaises(ValueError):
            stats.decode({**row, "status1":"CONFIRMED"})
        for rank, outcome in [("3", True), ("4", False)]:
            self.assertEqual(stats.decode({**row, "status1":"CONFIRMED", "rank1":rank})["pred"]["top3"], outcome)

    def test_direction(self):
        row = dict(zip(stats.COLUMNS, ("direct","1","b"*64,"1","CONFIRMED","CONFIRMED",
                                       "2","4","CONFIRMED","")))
        self.assertEqual(stats.decode(row)["pred"],
                         dict(objects=True, top3=False, geometry=True, combined=False))
        self.assertFalse(stats.decode({**row, "relation":"CONTRADICTED"})["pred"]["geometry"])
        for bad in ({"label":"2"}, {"rank1":"0"}, {"rank2":"82"}, {"relation":"NA"}, {"whole":"1"}):
            with self.assertRaises(ValueError):
                stats.decode({**row, **bad})

    def test_sources(self):
        repo = Path(__file__).resolve().parents[1]
        protocol = json.loads((stats.HOME/"protocol.json").read_bytes())
        self.assertEqual(protocol["observations"], 9374)
        self.assertEqual(protocol["photos"], 860)
        for name, expected in protocol["scripts"].items():
            paths = [path for base in ("experiments", "claimbind") for path in (repo/base).rglob(name)]
            self.assertEqual(len(paths), 1)
            self.assertEqual(hashlib.sha256(paths[0].read_bytes()).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
