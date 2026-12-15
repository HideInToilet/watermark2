"""Small deterministic checks of the numerical replays."""
from pathlib import Path
import sys
import numpy as np
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import evaluate as e
import measure as m


class Matched(unittest.TestCase):
    def test_same_frames_as_primary(self):
        rng=np.random.default_rng(503)
        z=rng.normal(size=(10,16384))
        mid,code=rng.normal(size=(2,16384))
        parts=np.stack((mid+code,mid,code))
        g=m.g
        banks=[g.bank(j,np.count_nonzero((g.RADIUS>=a)&(g.RADIUS<b)),4) for j,(a,b) in enumerate(g.BANDS)]
        values,ds=m.frame_data(z,parts,banks)
        primary=g.measure(z,parts,banks)
        for k in ("full","code"):
            np.testing.assert_allclose(values[k],primary["features"][k],atol=1e-10)
            for d in ds[k]:
                np.testing.assert_allclose(d@d.T,np.eye(4),atol=1e-10)
        np.testing.assert_allclose(values["full_random"],primary["random"],atol=1e-9)

    def test_remove_last_direction(self):
        rng=np.random.default_rng(42)
        hist=m.g.history(rng.normal(size=(6,110)))[0]
        new=rng.normal(size=(4,110))
        a=m.g.frame(new,hist)[0]
        b=m.g.frame(new[:3],hist)[0]
        np.testing.assert_allclose(a[:3],b,atol=1e-12)

    def test_tangent_bound(self):
        x=np.array([1.,0.,0.])
        for ratio in (.001,.15,.98):
            delta=np.array([-ratio**2,ratio*np.sqrt(1-ratio**2),0.])
            y=(x+delta)/np.linalg.norm(x+delta)
            self.assertAlmostEqual(np.linalg.norm(delta),ratio)
            self.assertAlmostEqual(x@y,np.sqrt(1-ratio**2))

    def test_pins(self):
        files=e.verified(ROOT/"plan.json",e.PLAN)
        self.assertTrue(all(m.c.digest(ROOT/k)==v for k,v in files.items()))


if __name__=="__main__":
    unittest.main()
