"""CPU-only math, custody and decision checks for the endpoint residual study."""
import copy
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import amplitude as amp
import amplitude_archive as archive
import amplitude_limits as limits
import freeze
import full_audit as full
import reprompt_audit as challenge
import reprompt_probe as rp


class AmplitudeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = freeze.load(ROOT/"amplitude_archive.json",
                              "49e7b9ebba10682e416b600098e71e82325c3d74e30082722b0ca1d19ebc8ec4")
        cls.ch = freeze.load(ROOT/"reprompt_challenge.json",full.CHALLENGE)

    def test_fit(self):
        fit = challenge.FIT
        self.assertEqual(fit["script"],freeze.digest(ROOT/"amplitude.py"))
        self.assertEqual(fit["n_cal"],454)
        prior = freeze.load(ROOT/"positive_holdout.json",amp.views.REFERENCE)
        for name,fold in fit["folds"].items():
            if name!="all":
                self.assertEqual(fold["n"],prior["folds"][name]["two_state"]["n"])
                self.assertEqual(len(set(fold["keys"])),4)
                self.assertNotIn(fit["folds"]["all"]["keys"][int(name)],fold["keys"])
            for mode,width in (("path",35),("last",7),("endpoint",0)):
                model = fold["rules"][mode]
                for k in ("mean","std","w"):
                    self.assertEqual(len(model[k]),width)
                    self.assertTrue(np.isfinite(model[k]).all())
                self.assertTrue(all(s>0 for s in model["std"]))

    def test_no_target_leakage(self):
        x = np.random.default_rng(17).uniform(.3,.9,size=(100,7,22))
        orig = amp.fit(x[:70],x[70:])
        changed = x.copy()
        changed[70:,2:6,21] *= .5
        alt = amp.fit(changed[:70],changed[70:])
        for mode in amp.MODES:
            self.assertEqual(orig[mode]["w"],alt[mode]["w"])
            self.assertAlmostEqual(alt[mode]["cut"]-orig[mode]["cut"],np.log(.5))
            self.assertAlmostEqual(min(amp.margins(z,orig)[mode] for z in x[70:]),0.)
        x[0,2,21] = 0
        with self.assertRaisesRegex(ValueError,"Invalid RMS"):
            amp.split(x,"path")

    def test_missing_and_inclusive(self):
        self.assertFalse(any(amp.predictions(False,None).values()))
        self.assertFalse(amp.predictions(True,None)["joint"])
        m = dict.fromkeys((*amp.MODES,*amp.ARMS),0.)
        self.assertTrue(amp.predictions(True,m)["joint"])
        for k in ("path","two_state"):
            self.assertFalse(amp.predictions(True,dict(m,**{k:-1.e-7}))["joint"])

    def test_archive(self):
        d = self.doc
        self.assertEqual(d["script"],freeze.digest(ROOT/"amplitude_archive.py"))
        self.assertEqual(d["fit"],rp.FIT)
        self.assertTrue(set(d["keys"].values()).isdisjoint(archive.FIT["folds"]["all"]["keys"]))
        self.assertEqual(archive.summarize(d["rows"],d["selected"]),d["summary"])
        self.assertEqual(len(set(r["source_sha"] for r in d["pgd"].values())),1)
        self.assertEqual({r["source"] for r in d["pgd"].values()},{"07_s150.png"})
        self.assertEqual(d["summary"]["panel_appd"]["sibling_imprint_s150"]["numerator"],1)
        self.assertEqual(d["summary"]["panel_appd"]["sibling_imprint_s150"]["two_state"],0)

    def test_challenge(self):
        self.assertEqual(self.ch["script"],freeze.digest(ROOT/"reprompt_audit.py"))
        self.assertEqual(challenge.CODE,freeze.digest(ROOT/"reprompt_probe.py"))
        self.assertEqual(challenge.summarize(self.ch["rows"],self.ch["pc"]),self.ch["summary"])
        self.assertEqual(sum(g["replay_mismatch"] for g in self.ch["summary"]["post"].values()),1)

    def test_fixed_panel(self):
        d = freeze.load(ROOT/"full_panel.json",limits.FIXED)
        self.assertEqual(d["script"],freeze.digest(ROOT/"full_audit.py"))
        self.assertEqual(full.PROBE,freeze.digest(ROOT/"full_panel.py"))
        self.assertEqual(d["challenge"],full.CHALLENGE)
        self.assertEqual(d["pc"],self.ch["pc"])
        self.assertEqual(full.describe(d["rows"],d["pc"]),d["summary"])
        ids = {r["identity"]["uid"] for r in d["rows"]}
        self.assertEqual(len(ids),8)
        self.assertTrue(ids.isdisjoint({r["identity"]["uid"] for r in self.ch["rows"]}))

    def assert_frontiers_equal(self, expected, actual):
        self.assertEqual(set(expected),set(actual))
        for mode,reference in expected.items():
            result = actual[mode]
            self.assertEqual(set(reference),set(result))
            for field,value in reference.items():
                label = f"{mode}.{field}"
                # Only computed extrema depend on the floating-point reduction order.
                if field in ("min_genuine","max_fake"):
                    self.assertAlmostEqual(value,result[field],delta=1.e-15,msg=label)
                else:
                    self.assertEqual(value,result[field],msg=label)

    def test_frontier_precision_and_decisions(self):
        row = limits.frontier([.003,.004],[.0035])
        adjacent = dict(row, min_genuine=np.nextafter(row["min_genuine"],np.inf),
                        max_fake=np.nextafter(row["max_fake"],-np.inf))
        self.assert_frontiers_equal({"last":row},{"last":adjacent})
        for field,delta in (("min_genuine",1.e-10),("max_fake",-1.e-10),
                            ("leaks_if_keep_all",1),("losses_if_reject_all",-1)):
            with self.subTest(field=field),self.assertRaises(AssertionError):
                self.assert_frontiers_equal({"last":row},{"last":dict(row,**{field:row[field]+delta})})

    def test_limits(self):
        d = json.loads((ROOT/"amplitude_limits.json").read_bytes())
        self.assertEqual(d["script"],freeze.digest(ROOT/"amplitude_limits.py"))
        self.assert_frontiers_equal(d["results"]["selected"],limits.analyze(self.ch["rows"]))
        rows = freeze.load(ROOT/"full_panel.json",limits.FIXED)["rows"]
        self.assert_frontiers_equal(d["results"]["fixed"],limits.analyze(rows))
        ties = limits.frontier([1.,2.,3.],[0.,1.])
        self.assertEqual((ties["leaks_if_keep_all"],ties["losses_if_reject_all"]),(1,1))

    def test_corrupt(self):
        for field in ("coverage","decision","fold","amplitude"):
            rows = copy.deepcopy(self.ch["rows"])
            row = next(x for x in rows if x["base"])
            if field=="coverage": rows.pop()
            if field=="decision": row["post_flags"]["joint"] = not row["post_flags"]["joint"]
            if field=="fold": row["identity"]["key"] = "00"*32
            if field=="amplitude": row["profile"][4][21] *= .8
            with self.subTest(field=field),self.assertRaises(ValueError):
                challenge.summarize(rows,self.ch["pc"])
