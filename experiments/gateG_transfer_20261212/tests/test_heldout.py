"""Offline replay of all decisions and group assignments on eight archived sources."""
from pathlib import Path
import copy
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import freeze
import heldout as h
import heldout_audit as audit_h
import positive_holdout as positive
import matched_views as views


class HeldOutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = freeze.load(ROOT/"positive_holdout.json",views.REFERENCE)
        cls.doc = freeze.load(ROOT/"heldout.json",cls.fit["heldout"])

    def test_replay(self):
        doc = self.doc
        self.assertEqual(doc["script"],freeze.digest(ROOT/"heldout_audit.py"))
        self.assertEqual(doc["probe"],freeze.digest(ROOT/"heldout.py"))
        self.assertEqual(doc["midpoint"],audit_h.MID)
        self.assertEqual(doc["high"],h.ts.CUTOFF)
        self.assertEqual(audit_h.describe(doc["rows"],doc["folds"]),doc["summary"])
        for c in h.CONDITIONS:
            summary = doc["summary"]["all"][c]
            self.assertEqual(summary["n"],8)
            self.assertLessEqual(summary["high"],summary["mid"])
            self.assertLessEqual(summary["mid"],summary["base"])
            for field in ("n","base","mid","leave_key_out"):
                self.assertEqual(summary[field],sum(doc["summary"][g][c][field] for g in ("COCO","SDP")))

    def test_excluded_key(self):
        keys = set()
        for i,fold in self.doc["folds"].items():
            self.assertEqual(len(fold["train_keys"]),4)
            self.assertNotIn(fold["omitted_key"],fold["train_keys"])
            self.assertEqual(len(fold["weights"]),14)
            self.assertAlmostEqual(fold["cut"],(fold["clean_min"]+fold["negative_max"])/2)
            keys.add(frozenset([fold["omitted_key"],*fold["train_keys"]]))
        self.assertEqual(len(keys),1)
        self.assertEqual(len(keys.pop()),5)
        self.assertEqual(len({f["omitted_key"] for f in self.doc["folds"].values()}),4)

    def test_benign(self):
        self.assertEqual(self.fit["script"],freeze.digest(ROOT/"positive_holdout.py"))
        for k,part in self.fit["folds"].items():
            for name,d in positive.MODES.items():
                params = part[name]
                self.assertEqual(params["n"],self.doc["folds"][k]["n_pos"])
                self.assertEqual(len(params["w"]),d)
                self.assertAlmostEqual(np.linalg.norm(params["w"]),1)
                self.assertAlmostEqual(params["cut"],min(params["floors"].values()))
                self.assertEqual(set(params["floors"]),set(positive.b.GENUINE))
        self.assertEqual(positive.evaluate(self.doc["rows"],self.fit["folds"]),self.fit["summary"])
        self.assertEqual(positive.ranking(self.doc["rows"]),self.fit["ranking"])

    def test_data_boundary(self):
        groups = dict.fromkeys(positive.b.GENUINE)
        train = {i:groups.copy() for i in range(5)}
        train[1]["sibling_imprint_s150"] = None
        with self.assertRaisesRegex(ValueError,"Unexpected training"):
            positive.fit(train,groups)

    def test_projection_views(self):
        doc = freeze.load(ROOT/"matched_views.json","90bfc3afca21c53405dfb40331bfdabb4c7703572df2bdee8c71961798b9655f")
        self.assertEqual(doc["script"],freeze.digest(ROOT/"matched_views.py"))
        self.assertEqual(doc["heldout"],self.fit["heldout"])
        self.assertEqual(set(doc["views"]),set(views.VIEWS))
        for name,entry in doc["views"].items():
            result = views.evaluate(name,entry["folds"],self.doc["rows"])
            self.assertEqual(result["accepted"],entry["accepted"])
            self.assertEqual(result["at_no_loss"],entry["at_no_loss"])
            for field in ("min_true","max_fake"):
                self.assertAlmostEqual(result[field],entry[field])
            for i,fold in entry["folds"].items():
                self.assertEqual(fold["n"],self.fit["folds"][i]["two_state"]["n"])
                self.assertAlmostEqual(np.linalg.norm(fold["w"]),1.)
        for record in self.doc["rows"]:
            if not record["row"]["eligible"]:
                continue
            z = np.asarray(record["row"]["profile"])
            a,c,beta = z[:,0],z[:,5],z[:,6]
            num = views.features(z,"numerator")[7:]
            np.testing.assert_allclose(num,a-beta*c)
            denom = np.sqrt(np.maximum(1.e-12,(1-beta**2)*(1-c**2)))
            np.testing.assert_allclose(num/denom,z[:,11],atol=1.e-6)

    def test_corruption(self):
        for case in ("pair","duplicate","coverage","seed","key","decision","profile"):
            with self.subTest(case=case):
                d = copy.deepcopy(self.doc)
                rows = d["rows"]
                if case=="pair": rows[1]["identity"]["clean_sha"] = "ff"*32
                if case=="duplicate": rows[-1]["rgb"] = rows[0]["rgb"]
                if case=="coverage": rows.pop()
                if case=="seed": rows[0]["row"]["pc_seed"] += 1
                if case=="key": d["folds"]["0"]["train_keys"][0] = d["folds"]["0"]["omitted_key"]
                if case=="decision":
                    flags = rows[0]["decision"]["accept"]
                    flags["mid"] = not flags["mid"]
                if case=="profile":
                    first = next(r for r in rows if r["row"]["eligible"])
                    first["row"]["profile"][0][5] += .1
                with self.assertRaises(ValueError):
                    audit_h.describe(rows,d["folds"])
