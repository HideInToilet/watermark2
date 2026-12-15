"""Decision-level checks without inference."""
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import evaluate as e


class FreshDecision(unittest.TestCase):
    @staticmethod
    def row(cond, base, h, j):
        return dict(uid=101,condition=cond,base=base,H=h,J=j,J_window=j,I=h,
                    code37=h,geometry37=h,V_only=j)

    def test_no_incremental_opportunity(self):
        rows = [self.row("clean",True,True,True),self.row("reprompt_sd15",True,False,False)]
        d = e.summarize(rows,np.array([[True]*512,[False]*512]))
        self.assertFalse(d["advance"])
        self.assertFalse(d["evaluable"])
        self.assertIsNone(d["random_zero_loss_zero_survivors"])

    def test_no_normal_sacrifice_and_random_cut(self):
        rows = [self.row("clean",True,True,True),self.row("reprompt_sd15",True,True,False)]
        random = np.ones((2,512),dtype=bool)
        random[1,:25] = False
        self.assertTrue(e.summarize(rows,random)["advance"])
        random[1,25] = False
        self.assertFalse(e.summarize(rows,random)["advance"])
        random[1,25] = True
        rows[0]["J"] = False
        self.assertFalse(e.summarize(rows,random)["advance"])

    def test_never_resurrect(self):
        rows = [self.row("clean",False,False,True)]
        with self.assertRaises(ValueError):
            e.summarize(rows,np.ones((1,512),dtype=bool))

    def test_unavailable_retains_prior(self):
        row = dict(uid=1,condition="clean",base=True,gate_h=True,unavailable="rank")
        outcome, random = e.apply(row,(None,)*5,None)
        self.assertTrue(outcome["J"] and random.all())
        row["gate_h"] = False
        outcome, random = e.apply(row,(None,)*5,None)
        self.assertFalse(outcome["J"] or random.any())

    def test_blind_calibration_and_matched_controls(self):
        if not all((e.fresh.I/name).is_file() for name in ("measurements.json","controls.json")):
            from reports.blind_watermark_20261214.evidence import ensure_raw
            ensure_raw(e.fresh.I)
        plan = e.verified(ROOT/"plan.json",e.PLAN)
        pars = e.training(plan,e.fresh.I)
        self.assertEqual(pars[0][0].shape,(512,8))
        self.assertEqual(plan["calibration"]["cut"],1.7406067559498763)
        self.assertAlmostEqual(np.linalg.norm(plan["calibration"]["axis"]),1.0)
