"""Exercise only synthetic vectors and the signed-off score records."""
from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import freeze
import two_state as ts
import xl_transfer as x
import xl_audit as audit
import xl_paired as paired


class XLTest(unittest.TestCase):
    def test_radius_lift(self):
        small = np.random.default_rng(41).normal(size=(3,4,64,64))
        large = np.zeros((3,4,128,128))
        large[:,:,::2,::2] = small
        ref = ts.measure(*small.reshape(3,-1))
        for side, vectors in ((64,small), (128,large)):
            np.testing.assert_array_equal(x.features(*vectors.reshape(3,-1),side=side),ref)

    def test_bad_input(self):
        for v in (np.zeros((3,65536)),np.full((3,65536),np.nan),np.ones((3,16384))):
            with self.assertRaises(ValueError):
                x.features(*v)

    def test_table(self):
        doc = freeze.load(ROOT/"xl_transfer.json",paired.ARCHIVE)
        self.assertEqual(doc["script"],freeze.digest(ROOT/"xl_audit.py"))
        self.assertEqual(doc["probe"],freeze.digest(ROOT/"xl_transfer.py"))
        self.assertEqual(doc["archive"],x.SUMMARY)
        self.assertEqual(doc["calibration"],x.CAL)
        self.assertEqual(doc["edges"],[a*2 for a in ts.BANDS])
        self.assertEqual(doc["cutoff"],ts.CUTOFF)
        self.assertEqual(audit.summarize(doc["rows"]),doc["summary"])
        self.assertEqual(sum(r["match"] for r in doc["rows"]),24)
        self.assertEqual(sum(bool(r["matches_delta"]) for r in doc["rows"]),24)
        self.assertEqual(doc["summary"][x.ARMS[0]]["erasing25"]["lost"],list(x.CASES[1:]))

    def test_corruption(self):
        for field in ("coverage","uid","score","keep","profile"):
            records = json.loads((ROOT/"xl_transfer.json").read_bytes())["rows"]
            first = records[0]
            if field=="coverage": records.pop()
            if field=="uid": first["identity"]["uid"] += 1
            if field=="score": first["score"] += 0.1
            if field=="keep": first["keep"] = not first["keep"]
            if field=="profile": first["profile"][0] = np.nan
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.summarize(records)
