"""Pair-level evidence, summaries, finite-panel bounds and sensitivity tests."""
import copy
import itertools
import json
import unittest

from experiments import claim_ordinary, claim_pairs as pairs, claim_visual as visual


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = pairs.read()
        cls.review = visual.read_review(pairs.DEFAULT.with_name("visual.csv"))

    def test_exact(self):
        out = pairs.study(self.rows)
        self.assertEqual(len(self.rows), 576)
        self.assertEqual(json.loads(pairs.DEFAULT.with_name("counts.json").read_bytes()), out)
        self.assertEqual(out["five"]["normal"]["global_pass"], 63)
        self.assertEqual(out["five"]["normal"]["valid"], 60)
        self.assertEqual(out["five"]["normal"]["full"], 54)
        self.assertEqual(out["five"]["attempts"], out["two"]["attempts"])
        self.assertEqual(out["five"]["all_four"]["full"], 11)
        self.assertEqual(out["five"]["extra_refusals"],
                         {"n":19, "sources":9, "exact":16,
                          "reasons":{"crc":3, "conflict":7, "spatial":1, "unresolved":8}})
        self.assertEqual(sum(1-r["detected"] for r in self.rows), 1)

    def test_pairing_and_margins(self):
        result = pairs.study(self.rows)["five"]["attempts"]
        bounds = claim_ordinary.study()["five_ordinary_and_refuse"]
        for t, expect in zip(pairs.EDITS, ((0,0,45,45,0), (3,3,18,16,1),
                                              (7,8,35,29,1), (25,23,44,23,4)), strict=True):
            x = result[t]
            self.assertEqual(tuple(x[k] for k in ("global_pass","valid","full","wins","losses")), expect)
            self.assertEqual(x["gain"], x["wins"]-x["losses"])
            lo, hi = bounds[t]["gain"]
            self.assertLessEqual(lo, x["gain"])
            self.assertLessEqual(x["gain"], hi)

    def test_malformed(self):
        for bad in (self.rows[:-1], self.rows[1:]+[self.rows[1]]):
            with self.assertRaises(ValueError):
                pairs.validate(bad)
        for field in ("global_pass", "detected", "confirmed", "full", "crc", "spatial"):
            x = copy.deepcopy(self.rows)
            r = next(r for r in x if r["full"])
            r[field] = 1-r[field]
            with self.assertRaises(ValueError):
                pairs.validate(x)

    def test_review(self):
        x = visual.study(self.rows, self.review)
        self.assertEqual([x["original"][k]["n"] for k in visual.LABELS], [46,10,8])
        for name, expect in zip(visual.DIFFUSION, ((12,10,1,-7,14,0), (43,37,11,12,29,6)), strict=True):
            a = x[name]["strict"]["V"]
            b = x[name]["joint"]
            self.assertEqual((a["n"], a["global_pass"], a["full"],
                              b["lower"], b["upper"], b["flips_to_nonpositive"]), expect)
            self.assertEqual(sum(v["n"] for v in x[name]["strict"].values()), 64)

    def test_sensitivity_by_complete_enumeration(self):
        nested = ((0,0),(1,0),(1,1))
        cases = [(g,f,q,r,y) for (g,f),(q,r),y in
                 itertools.product(nested,nested,("P","V","U"))]
        for panel in itertools.product(cases, repeat=2):
            expected = []
            for y in itertools.product("VP", repeat=2):
                flips = sum(a[4] not in ("U",label) for a,label in zip(panel,y))
                net = sum(fn*int(f==(label=="P"))-gn*int(g==(label=="P"))
                          for (gn,fn,g,f,_),label in zip(panel,y))
                expected.append((flips,net))
            fixed = [v for n,v in expected if n == 0]
            sensitivity = min((n for n,v in expected if v <= 0), default=None)
            got = visual.net_range(panel)
            self.assertEqual((got["lower"],got["upper"]), (min(fixed),max(fixed)))
            self.assertEqual(got["flips_to_nonpositive"], sensitivity)


if __name__ == "__main__":
    unittest.main()
