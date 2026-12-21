import copy
import json
from pathlib import Path
import unittest
import numpy as np

from claimbind import object_rank
from experiments import replay_analysis as replay


class Ranks(unittest.TestCase):
    def test_ties(self):
        scores = np.zeros(81)
        scores[0:3] = 1
        cls = object_rank.OBJECTS[0]
        self.assertEqual(object_rank.position(scores, cls), 3)
        self.assertEqual(object_rank.position(scores, object_rank.OBJECTS[-1]), 81)
        for data in (np.ones(80), np.full(81, np.nan)):
            with self.assertRaises(ValueError):
                object_rank.position(data, cls)

    def test_gate(self):
        good = dict(kind="color", rank=3, exact_count=None)
        count = dict(kind="count", rank=None, exact_count=False)
        self.assertTrue(object_rank.accepts([good, count]))
        self.assertFalse(object_rank.accepts([good, count], exact=True))
        self.assertFalse(object_rank.accepts([good, {**good, "rank": 4}]))
        self.assertFalse(object_rank.accepts([{**good, "rank": None}]))
        for group in ([], [{**good, "rank": 0}], [{**good, "rank": 82}]):
            with self.assertRaises(ValueError):
                object_rank.accepts(group)

    def test_details(self):
        for item in (["count", "CONFIRMED", 2, False, 0],
                     ["presence", "CONFIRMED", None, None, 0],
                     ["color", "CONFIRMED", 82, None, 0],
                     ["presence", "CONFIRMED", 2, None, 1]):
            with self.assertRaises(ValueError):
                replay.read_details(json.dumps([item]))


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = replay.load()
        cls.result = replay.analyze(cls.data)

    def test_exact_results(self):
        self.assertEqual(self.result, json.loads((replay.DIR/"replay_results.json").read_bytes()))
        self.assertEqual(self.result["matches"]["global_pass"]["changed"], [])
        self.assertEqual(self.result["matches"]["replay"]["changed"], [["S50","JPEG25",3]])
        self.assertEqual(self.result["diagnostic"]["claims"], 949)
        self.assertEqual(self.result["diagnostic"]["crops"], 815)
        self.assertTrue(any(r["rho"] is not None and r["rho"] > 1 for r in self.data))

    def test_shared_archive(self):
        expected = json.loads((replay.DIR/"replay_protocol.json").read_bytes())
        self.assertEqual(expected["ranks"]["limit"], object_rank.LIMIT)
        import hashlib
        base = Path(__file__).resolve().parents[1]
        for name, digest in [("claimbind/object_rank.py", expected["ranks"]["check"]),
                             ("experiments/replay/rank_archive.py", expected["ranks"]["protocol"]),
                             ("experiments/replay/claim_replay.py", expected["ranks"]["reader"]),
                             ("experiments/replay/export_replay.py", expected["export"])]:
            self.assertEqual(hashlib.sha256((base/name).read_bytes()).hexdigest(), digest)

    def test_swapped_or_missing(self):
        for case in (self.data[:-1], self.data[1:]+[self.data[1]]):
            with self.assertRaises(ValueError):
                replay.validate(case)
        rows = copy.deepcopy(self.data)
        row = next(r for r in rows if r["source"]=="S01" and r["task"]=="Clean")
        row["old_full"] ^= 1
        with self.assertRaises(ValueError):
            replay.validate(rows)

    def test_cost(self):
        v = self.result["visual"]
        self.assertEqual([v[k]["five"] for k in replay.MODES], [54,55,55,47,46])
        self.assertEqual([v[k]["original"]["N"]["clean"] for k in replay.MODES], [9,9,9,3,2])
        self.assertEqual([v[k]["original"]["Y"]["five"] for k in replay.MODES], [43,43,43,42,42])
        self.assertEqual([v[k]["DiffusionObjectSwap"]["strict"]["V"]["full"] for k in replay.MODES],
                         [11,11,11,7,5])


if __name__ == "__main__":
    unittest.main()
