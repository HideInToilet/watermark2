from collections import Counter
import json
import unittest
from unittest.mock import patch
import numpy as np

from experiments.gateH_late_20261214 import late, frontier, replay, screen196, influence


class LateTest(unittest.TestCase):
    def test_partial_and_invariances(self):
        rng = np.random.default_rng(462)
        z = rng.normal(size=(3, 16384))
        scores = []
        for lo, hi in late.BANDS:
            x = z[:, (late.RADIUS >= lo) & (late.RADIUS < hi)]
            x /= np.linalg.norm(x, axis=1)[:, None]
            u, end, key = x
            a, b, c = u@key, u@end, end@key
            scores.append(round((a-b*c)/np.sqrt((1-b*b)*(1-c*c)), 8))
        expected = sum(scores)/2
        self.assertEqual(late.measure(*z), expected)
        self.assertEqual(late.measure(z[0]+2*z[1], 3*z[1], z[2]-z[1]), expected)
        self.assertEqual(late.measure(z[0], z[1], -z[2]), -expected)
        z[:, late.RADIUS < 40] = 0
        self.assertEqual(late.measure(*z), expected)
        with self.assertRaises(ValueError):
            late.measure(z[1], z[1], z[2])
        with self.assertRaises(ValueError):
            late.measure(*np.full((3, 16384), np.nan))

    def test_window(self):
        self.assertTrue(late.accepts(True, 0., 0., .06))
        self.assertFalse(late.accepts(True, 0., .003, .06001))
        self.assertTrue(late.accepts(True, 0., .003001, .06001))
        for args in ((False, 0., .01, 0.), (1, 0., .01, 0.), (True, -.01, .01, 0.),
                     (True, .01, -.01, 0.), (True, 1., 1., float("nan")), (True, 0., 1., 2.)):
            self.assertFalse(late.accepts(*args))

    def test_bad_profile(self):
        profile = replay.load("full_panel")["rows"][0]["profile"]
        profile[4][15] += .05
        with self.assertRaises(ValueError):
            late.archived(profile)

    def test_replay(self):
        data = replay.result()
        self.assertEqual(len(data["records"]), 589)
        counts = data["development"]
        self.assertEqual([counts["reprompt"][k] for k in replay.METHODS], [19,19,8,6,8,3,3])
        self.assertEqual((counts["clean"]["combined"], counts["edits"]["combined"]), (37,184))
        self.assertEqual(data["reprompt_sources"]["combined"], 3)
        self.assertEqual(sum(data["strata"][k]["regen_s06"]["combined"]
                             for k in ("panel_dct", "panel_appd")), 10)
        self.assertFalse(any(r["combined"] and not r["previous"] for r in data["records"]))
        self.assertEqual(data["linear"]["minimum"], 4)
        expected = json.loads((replay.HERE/"results.json").read_bytes())
        self.assertEqual(data, expected)

    def test_integer_certificate_on_small_grids(self):
        # Independent exhaustive comparison, including tied projections.
        rng = np.random.default_rng(42)
        for _ in range(12):
            pts = rng.integers(-2, 3, (14, 2)).tolist()
            got = frontier.optimum(pts[:4], pts[4:8], pts[8:])
            best = 6
            for a in range(-10, 11):
                for b in range(-10, 11):
                    p = [a*x+b*y for x,y in pts]
                    cut = min(min(p[:4]), sorted(p[4:8])[1])
                    best = min(best, sum(v >= cut for v in p[8:]))
            self.assertEqual(got["minimum"], best)
        self.assertEqual(frontier.optimum([(1,1)], [(1,1)]*2, [(1,1)])["minimum"], 1)

    def test_key_deletion(self):
        impact = influence.analyze(replay.result()["records"])
        self.assertEqual(impact, json.loads((replay.HERE/"influence.json").read_bytes()))
        self.assertEqual([k for k,r in impact.items() if r["combined"] == r["affine"]], ["C0", "D5"])

    def test_archive_screen(self):
        plan = list(screen196.sources())
        self.assertEqual(len(plan), 8)
        passed = Counter(c for _,_,_,d in plan for c,v in d.items() if v["row"]["raw"]["accept"])
        self.assertEqual((sum(passed.values()), passed["reprompt_sd15"], passed["reprompt_sd21"]), (30,2,0))
        with self.assertRaises(ValueError):
            screen196.reduce_panel([])
        with patch.object(screen196.sys, "platform", "win32"), self.assertRaises(RuntimeError):
            screen196.worker(0)
