"""Synthetic geometry and early rejection. No model or weights needed."""
from pathlib import Path
import sys
import json
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import two_state as ts
import freeze
sys.path.insert(0,str(ROOT.parent / "gateF_trajectory_20261212"))
import probe


class TestTwoState(unittest.TestCase):
    def test_pilot_measurements(self):
        doc = json.loads((ROOT/"timing.json").read_bytes())
        self.assertEqual(doc["script"], freeze.digest(ROOT/"timing.py"))
        self.assertEqual(doc["module"], freeze.digest(ROOT/"two_state.py"))
        self.assertEqual(doc["plan"], ts.PLAN)
        self.assertEqual(len(doc["rows"]),8)
        self.assertEqual({(x["i"],x["condition"]) for x in doc["rows"]},
                         {(i,k) for i in range(4) for k in ("clean","s150")})
        for row in doc["rows"]:
            self.assertTrue(row["pc_match"] and row["base_match"] and row["decision_match"])
            self.assertEqual(row["accepted"], row["base"] and row["score"]>=ts.CUTOFF)
            self.assertEqual(row["accepted"], row["reference"])
            self.assertGreater(row["median_extra_cpu_ms"],0)

    def test_projection(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(6,16384))
        ref = rng.normal(size=16384)
        profile = np.asarray(probe.profile(x,ref))
        feat = ts.measure(x[0],x[5],ref)
        np.testing.assert_allclose(feat, np.r_[profile[:,5],profile[:,11]],rtol=0.,atol=1e-8)
        self.assertEqual(len(ts.WEIGHTS),len(feat))
        self.assertAlmostEqual(ts.CUTOFF,20.88464010691284)

    def test_invalid(self):
        for z in (np.zeros(16384),np.full(16384,np.nan),np.ones(16)):
            with self.assertRaises(ValueError):
                ts.measure(z,z,z)

    def test_failed_base(self):
        self.assertEqual(ts.apply(False,None,None,None,None,None,None),(False,None))
        with self.assertRaises(TypeError):
            ts.apply("Unverified",None,None,None,None,None,None)
        self.assertEqual(ts.apply(True,None,None,{"invalid_input":True},None,None,None),(False,None))
