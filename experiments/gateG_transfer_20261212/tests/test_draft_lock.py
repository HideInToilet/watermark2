"""CPU-only checks of the paired screen, signal support and archived decisions."""
from pathlib import Path
import copy
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import draft_read_audit as audit
from draft_read_audit import rd,a,d,p,load,digest


class DraftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = load(ROOT/"draft_results4.json",
                         "3fdce44951466b4dc9c72376035b988337fabad590bbc37130a7180b9fa6eb97")
        cls.base = load(ROOT/"draft_results8.json",rd.PRIOR)
        cls.read = load(ROOT/"draft_read.json",
                        "8571ff78f8d569ed4a9fac3fb9ae755b12bf8ec416d45b7bd16425f432d388f9")

    def test_provenance(self):
        self.assertEqual(d.CODE,p.SOURCE)
        self.assertEqual(p.CODE,a.PAIR)
        self.assertEqual(rd.CODE,audit.READ)
        self.assertEqual(digest(ROOT/"draft_band.py"),audit.BAND)
        self.assertEqual(self.read["script"],digest(ROOT/"draft_read_audit.py"))
        self.assertEqual(self.read["prior"],rd.PRIOR)
        for doc in (self.base,self.first):
            self.assertEqual(doc["script"],digest(ROOT/"draft_audit.py"))
            self.assertEqual(doc["points"],a.CUTS)
            self.assertEqual(doc["pc"],a.PC)
            self.assertEqual(doc["paired"],a.PAIR)
        self.assertEqual(self.first["units"],self.base["units"][:4])
        self.assertEqual(self.first["summary"],a.summarize(self.first["units"],["diagnostic"]))

    def test_spectral_support(self):
        r = np.tile(np.hypot(*np.indices((64,64))).ravel(),4)
        x,y = np.random.default_rng(17).normal(size=(2,len(r)))
        v = d.projected.variants(x,y,r)
        z = rd.splice(x,y,r)
        np.testing.assert_allclose(v["projected"],z,atol=1e-14)
        np.testing.assert_array_equal(z[r==40],y[r==40])
        self.assertAlmostEqual(np.linalg.norm(v["matched"]-x),np.linalg.norm(z-x))
        with self.assertRaises(ValueError):
            rd.splice(x,y,r[:-1])

    def test_counts(self):
        tables = audit.summarize(self.base,self.read["entries"])
        self.assertEqual(tables,self.read["summary"])
        rows = tables["all"]
        for metric,counts in (("original",[8,4,7,6,0,1]),("band",[8,5,8,6,0,1])):
            self.assertEqual([rows[c][metric] for c in p.CONDS],counts)
        self.assertEqual([rows["edits"][k] for k in ("sign","ecc","veto","aligned","exact","band")],
                         [24,19,16,17,21,19])
        before = self.base["summary"]["all"]["full"]
        self.assertEqual([before[c]["low"] for c in p.CONDS],[6,6,6,5,0,3])

    def test_source_and_score_mismatch(self):
        units = copy.deepcopy(self.base["units"])
        with self.assertRaisesRegex(ValueError,"Coverage"):
            a.summarize(units[:-1],list(d.GROUPS))
        units[0]["id"]["uid"] = 151
        with self.assertRaisesRegex(ValueError,"Source"):
            a.summarize(units,list(d.GROUPS))
        item = copy.deepcopy(self.read["entries"]["150_jpeg25"])
        item["band"]["score"] += .01
        with self.assertRaisesRegex(ValueError,"Blind score"):
            audit.validate(self.base["units"][0],"jpeg25",item)
        with self.assertRaisesRegex(ValueError,"Evidence"):
            audit.validate(self.base["units"][0],"clean",item)

    def test_changed_cases(self):
        changed = []
        for u in self.base["units"]:
            for c in p.CONDS[4:]:
                uid = u["id"]["uid"]
                r = audit.validate(u,c,self.read["entries"][f"{uid}_{c}"])
                if r["band"]!=u["variants"]["full"]["rows"][c]["low"]:
                    changed.append((uid,c,r["band"]))
        self.assertEqual(changed,[(i,"reprompt_sd15",int(i==50)) for i in [150,160,50,60]])
