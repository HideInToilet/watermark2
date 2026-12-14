"""CPU-only reconstruction of the two 4-key panels and post hoc calibration."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import draft_floor as floor
import draft_next as nxt
from draft_floor import b,f,p,load,digest,audit


class FreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = load(ROOT/"draft_four.json",b.PRIOR)
        cls.balance = load(ROOT/"draft_balance.json",floor.BALANCE)
        cls.plan = nxt.plan()
        cls.floor = load(ROOT/"draft_floor.json",cls.plan["floor"])

    def test_first(self):
        doc = self.first
        self.assertEqual(doc["audit"],digest(ROOT/"draft_four_audit.py"))
        self.assertEqual(doc["worker"],f.CODE)
        self.assertEqual(doc["cuts"],f.CUT)
        summary = audit.a.summarize(doc["units"])
        self.assertEqual(summary,doc["summary"])
        for k,expected in dict(full=[3,10,1],projected=[4,7,2],band=[4,8,2],
                               dct=[4,8,0],appd=[4,8,0]).items():
            self.assertEqual([summary[k][c]["accept"] for c in ("clean","edits","reprompt")],expected)

    def test_band_energy_and_observations(self):
        r = np.tile(np.hypot(*np.indices((64,64))).ravel(),4)
        y = np.random.default_rng(24).normal(size=len(r))
        z,scales = b.balance(y,r)
        for i,(lo,hi) in enumerate(zip(b.BANDS,b.BANDS[1:])):
            sel = (r>=lo)&(r<hi)
            self.assertAlmostEqual(np.mean(z[sel]**2),1.)
            np.testing.assert_allclose(y[sel],scales[i]*z[sel])
        with self.assertRaisesRegex(ValueError,"Degenerate"):
            b.balance(np.zeros_like(y),r)
        doc = self.balance
        self.assertEqual(doc["script"],digest(ROOT/"draft_balance_audit.py"))
        self.assertEqual(doc["prior"],b.PRIOR)
        table = audit.summarize(self.first,doc["units"])
        self.assertEqual(doc["summary"],table)
        for unit in doc["units"]:
            for v in unit["rows"].values():
                for k in ("score","sign"):
                    self.assertEqual(v["original"][k],v["balanced"][k])

    def test_floor_and_key_folds(self):
        data = floor.records()
        self.assertEqual(floor.report(data),self.floor)
        dev,fresh = copy.deepcopy(data["band"])
        low = floor.floor(dev)
        self.assertEqual(low,self.plan["cut"])
        for unit in dev:
            for c in p.CONDS[4:]:
                unit["scores"][c] = 1.0
        self.assertEqual(floor.floor(dev),low)
        self.assertEqual(floor.count(fresh,low),dict(clean=4,edits=8,reprompt=0))
        self.assertEqual(self.floor["analysis"]["band"]["cross"],dict(clean=8,edits=17,reprompt=0))

    def test_reject_mixed_inputs(self):
        units = copy.deepcopy(self.first["units"])
        units[2]["id"]["key"] = units[1]["id"]["key"]
        with self.assertRaisesRegex(ValueError,"Key reuse"):
            audit.a.summarize(units)
        for field,value in (("seed",5),("pc",True)):
            r = copy.deepcopy(self.first["units"][0]["arms"]["projected"]["clean"]["row"])
            seed = r["seed"]
            r[field] = value
            with self.assertRaises(ValueError):
                audit.a.verify(r,"projected",seed)
        r = copy.deepcopy(self.first["units"][0]["arms"]["projected"]["clean"]["row"])
        r["band"]["accept"] = False
        with self.assertRaisesRegex(ValueError,"Verdict"):
            audit.a.verify(r,"projected",r["seed"])

    def test_panel_isolation(self):
        original = f.CUT.copy()
        first = f.config()
        fixed = load(ROOT/"plan.json",first["plan"])["cohorts"]
        rows = fixed["pilot"]+fixed["confirm"]+first["sources"]+self.plan["sources"]
        self.assertEqual(len({r["uid"] for r in rows}),412)
        self.assertEqual(len({r["prompt"] for r in rows}),412)
        self.assertEqual(first["reprompt_indices"]+self.plan["reprompt_indices"],list(range(8)))
        with nxt.panel():
            self.assertEqual(f.CUT,dict(original,projected=self.plan["cut"]))
            self.assertEqual(f.config(),self.plan)
        self.assertEqual(f.CUT,original)
        self.assertEqual(f.config(),first)

    def test_decision_requires_both_controls(self):
        def row(clean,edits,rp):
            return dict(clean=dict(accept=clean),edits=dict(accept=edits),reprompt=dict(accept=rp))
        controls = dict(appd=row(3,8,0),dct=row(4,10,1))
        for candidate,expected in [((4,11,0),True),((3,11,0),False),((4,10,0),False),((4,11,1),False)]:
            self.assertEqual(nxt.advance(dict(controls,band=row(*candidate))),expected)

    def test_prospective_validation(self):
        import draft_effects as effects
        doc = load(ROOT/"draft_next.json",effects.SECOND)
        self.assertEqual(doc,nxt.verify(doc["units"]))
        self.assertEqual(doc["cuts"]["projected"],self.plan["cut"])
        self.assertEqual(doc["worker"],nxt.CODE)
        for u in doc["units"]:
            self.assertEqual(u["id"]["reprompt"],4+u["id"]["slot"])
        self.assertEqual(f.CUT["projected"],f.d.ra.TH)
        self.assertFalse(doc["advance"])
        old = copy.deepcopy(doc["units"])
        old[0]["id"]["key"] = self.first["units"][1]["id"]["key"]
        with self.assertRaisesRegex(ValueError,"Key overlap"):
            nxt.verify(old)

    def test_incremental_effect(self):
        import draft_effects as effects
        report = load(ROOT/"draft_effects.json","c2884e82a6c09a25890179da462a277dd74c45561a9e99921e66f5d501c29d5b")
        self.assertEqual(effects.report(),report)
        panel = report["panels"]["second"]
        for name,counts in (("fixed",[4,7,0]),("old",[4,7,0]),("fixed_without_pc",[4,10,0]),
                            ("old_without_pc",[4,11,1])):
            self.assertEqual([len(panel[name][k]["pass"]) for k in ("clean","edits","reprompt")],counts)
        for c in ("clean","edits","reprompt"):
            self.assertEqual(panel["old"][c]["pass"],panel["fixed"][c]["pass"])
        self.assertEqual(len(panel["fixed"]["edits"]["both"]),1)
        self.assertEqual(len(panel["fixed"]["edits"]["pc"]),3)
        self.assertEqual(len(panel["fixed"]["edits"]["no_payload"]),1)
