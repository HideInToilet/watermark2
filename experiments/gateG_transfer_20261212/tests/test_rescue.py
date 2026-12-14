"""Recompute the study decisions from the stored vectors, without models."""
from pathlib import Path
import sys
import json
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import benign_fit as b
import xl_next as xl
import rescue
import midpoint
import xl_paired as paired
import freeze
import two_state as ts


class RescueTests(unittest.TestCase):
    def test_paired(self):
        doc = freeze.load(ROOT/"xl_paired.json",b.PAIRED)
        self.assertEqual(doc["code"],freeze.digest(ROOT/"xl_paired.py"))
        self.assertEqual(len(doc["rows"]),4)
        for i,r in enumerate(doc["rows"]):
            old = paired.prior(i)
            self.assertEqual(r["identity"],old["identity"])
            self.assertEqual(r["profile"],old["profile"])
            self.assertEqual(r["base"],old["base"])
            self.assertEqual(r["baseline"]["raw_matches"]-r["archived"]["raw_matches"],old["matches_delta"])
            pred = xl.decide(r["base"],r["profile"])
            self.assertFalse(pred["keep"])
            self.assertEqual(pred["combined"],r["base"])

    def test_fit(self):
        doc = freeze.load(ROOT/"benign_fit.json",xl.FIT)
        self.assertEqual(doc["code"],freeze.digest(ROOT/"benign_fit.py"))
        self.assertEqual(doc["n_cal"]["clean"],50)
        self.assertEqual(doc["n_pos"],359)
        for method,data in doc["methods"].items():
            self.assertEqual(len(data["rows"]),8*12+4*3)
            self.assertAlmostEqual(data["cutoffs"]["clean"],data["minima"]["clean"])
            self.assertAlmostEqual(data["cutoffs"]["all_edits"],min(data["minima"].values()))
            for k,cut in data["cutoffs"].items():
                self.assertEqual(data["results"][k],b.summarize(data["rows"],cut))
        self.assertAlmostEqual(np.linalg.norm(xl.RULE["weights"]),1.)
        self.assertAlmostEqual(doc["methods"]["frozen"]["cutoffs"]["clean"],ts.CUTOFF)

    def test_covariance(self):
        pos = np.random.default_rng(401).normal(.3,.2,(80,14))
        w = b.direction(pos)
        cov = np.cov(pos.T)
        v = (cov+.1*np.diag(np.diag(cov)))@w
        mean = pos.mean(0)
        np.testing.assert_allclose(v/np.linalg.norm(v),mean/np.linalg.norm(mean))

    def test_fail_closed(self):
        for base,profile in [(True,None),(False,np.sign(ts.WEIGHTS))]:
            self.assertFalse(xl.decide(base,profile)["combined"])
        for profile in (np.zeros(11),np.full(14,np.nan),np.full(14,1.2)):
            with self.assertRaises(ValueError):
                xl.decide(True,profile)

    def assertDecision(self,r):
        pred = r["decision"]
        if r["profile"] is None:
            self.assertFalse(pred["combined"])
            return
        a = np.dot(r["profile"],ts.WEIGHTS)
        bscore = np.dot(r["profile"],xl.RULE["weights"])
        self.assertAlmostEqual(a,pred["frozen"])
        self.assertAlmostEqual(bscore,pred["positive"])
        self.assertEqual(r["base"] and a>=ts.CUTOFF,pred["keep"])
        self.assertEqual(r["base"] and bscore>=xl.RULE["cutoffs"]["all_edits"],pred["rescue"])
        self.assertEqual(pred["combined"],pred["rescue"] or pred["keep"])

    def test_sd_archive(self):
        doc = freeze.load(ROOT/"rescue.json","71cbef19a2b20b464cc73134119337f856664cf13137d5f0903f214d1c167178")
        self.assertEqual(doc["code"],freeze.digest(ROOT/"rescue.py"))
        self.assertEqual(doc["rule_code"],freeze.digest(ROOT/"xl_next.py"))
        self.assertEqual(doc["summary"],rescue.summary(doc["rows"]))
        self.assertEqual(len(doc["rows"]),24*12)
        for r in doc["rows"]:
            self.assertDecision(r)
        for group in doc["summary"].values():
            self.assertEqual(group["s150"]["combined"],0)
            edits = group["edits"]
            self.assertEqual(edits["base"]-edits["combined"],edits["missing"])

    def test_midpoint(self):
        doc = freeze.load(ROOT/"midpoint.json","7c589e8dea1fab418cc84731b3a94b9c46d8ce9f5535c9c9f11c46483d1a53cd")
        self.assertEqual(doc["code"],freeze.digest(ROOT/"midpoint.py"))
        scores = [v for v in doc["source_scores"] if v is not None]
        self.assertEqual(len(scores),39)
        self.assertAlmostEqual(doc["cutoff"],(max(scores)+ts.CUTOFF)/2)
        self.assertEqual(doc["results"],midpoint.compare(doc["cutoff"]))
        self.assertTrue(all(r["discordant"]==0 for g in doc["results"].values() for r in g.values()))

    def test_second_position(self):
        doc = freeze.load(ROOT/"xl_next.json",midpoint.NEXT)
        self.assertEqual(doc["code"],freeze.digest(ROOT/"xl_next.py"))
        self.assertEqual([(r["identity"]["uid"],r["identity"]["condition"]) for r in doc["rows"]],
                         [(uid,c) for uid in xl.CASES for c in xl.x.CONDS])
        for r in doc["rows"]:
            self.assertEqual(r["identity"]["fit"],xl.FIT)
            self.assertEqual(r["base"],r["reason"]=="accepted")
            self.assertDecision(r)
