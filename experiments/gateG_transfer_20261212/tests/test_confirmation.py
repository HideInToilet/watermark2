"""Boundary and integrity checks without loading any image or model."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import audit
import freeze
import confirm
import screen


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.doc = freeze.load(ROOT/"plan.json", audit.PLAN)

    def test_disjoint(self):
        c = self.doc["cohorts"]
        self.assertEqual((len(c["pilot"]),len(c["confirm"])),(4,400))
        samples = c["pilot"]+c["confirm"]
        self.assertEqual({r["split"] for r in samples},{"train2017"})
        for k in ("caption_id","uid","prompt"):
            self.assertEqual(len({r[k] for r in samples}),404)
        self.assertEqual(freeze.digest(ROOT/"freeze.py"), self.doc["code_sha"])

    def test_bound(self):
        self.assertIsNone(audit.upper(0,0))
        self.assertGreater(audit.upper(0,298),.01)
        self.assertLess(audit.upper(0,299),.01)
        self.assertGreater(audit.upper(1,400),.01)
        self.assertEqual(audit.upper(5,5),1.)
        self.assertAlmostEqual(audit.upper(1,2),.95**.5)
        with self.assertRaises(ValueError):
            audit.upper(5,4)

    def test_small_batches(self):
        self.assertEqual(sorted(i for s in range(4) for i in confirm.assignment(s)), list(range(16)))
        parts = [list(confirm.assignment(s, 25, 33)) for s in range(4)]
        self.assertEqual(parts, [[28,32], [25,29], [26,30], [27,31]])
        for start,stop in ((-1,16),(0,401),(20,20)):
            with self.assertRaises(ValueError):
                confirm.assignment(1,start,stop)

    def test_exploratory_counts(self):
        all_units = json.loads((ROOT/"screen23.json").read_bytes())
        self.assertEqual(all_units["completed"],screen.summarize(all_units["units"]))
        doc = json.loads((ROOT/"screen20.json").read_bytes())
        self.assertEqual(doc["units"],all_units["units"][:20])
        self.assertEqual(doc["plan"],audit.PLAN)
        self.assertEqual(doc["scope"],"exploratory")
        self.assertEqual([u["index"] for u in doc["units"]],list(range(20)))
        self.assertEqual(doc["first16"], screen.summarize(doc["units"][:16]))
        self.assertEqual(doc["completed"], screen.summarize(doc["units"]))
        for u in doc["units"]:
            self.assertEqual(set(u["decisions"]),set(audit.CONDITIONS))
            for r in u["decisions"].values():
                self.assertFalse((r["new"] or r["source_only"]) and not r["base"])

    def test_clean_diagnostic(self):
        d = json.loads((ROOT/"diagnostic.json").read_bytes())
        self.assertEqual(d["script"], freeze.digest(ROOT/"diagnostic.py"))
        samples = json.loads((ROOT/"screen23.json").read_bytes())["units"]
        by_id = {x["index"]:x for x in samples}
        rejected = {i for i,x in by_id.items() if not x["decisions"]["clean"]["base"]}
        self.assertEqual({r["index"] for r in d["rows"]}, rejected | {0})
        for r in d["rows"]:
            self.assertEqual(by_id[r["index"]]["sha"], r["source_sha"])
            self.assertEqual(r["replay"],r["original"])
            self.assertEqual(r["replay"],r["oracle"])
            self.assertEqual(r["payload_errors"],0)
            self.assertFalse(r["pc_flag"])
            self.assertEqual(r["oracle"] < d["threshold"], r["index"] in rejected)
        a = json.loads((ROOT/"archive.json").read_bytes())
        self.assertEqual(a["script"], freeze.digest(ROOT/"archive.py"))
        for c in ("reprompt_sd21","reprompt_sd15"):
            self.assertEqual(a["results"][c]["without_semantic"]["post"],76)
            self.assertEqual(a["results"][c]["source"]["post"],0)

    def test_replay(self):
        rule = self.doc["rule"]
        raw = dict(eligible=True,raw="Watermarked",pre_base=True,pre_new=False,
                   base=True,new=False,base_alert=False,new_alert=True,pc_flag=False,
                   drift=2,semantic=35.,profile=[[0.]*22 for _ in range(7)],
                   scores={k:0. for k in rule["readouts"]})
        out = audit.replay(raw,rule,25,9)
        self.assertFalse(out["two_state"])
        for field, altered in (("new",True),("pre_new",True),("pc_flag",True),("semantic",24.)):
            with self.assertRaises(ValueError):
                audit.replay(dict(raw,**{field:altered}),rule,25,9)
        tampered = copy.deepcopy(raw)
        tampered["profile"][2][11] = .5
        with self.assertRaises(ValueError):
            audit.replay(tampered,rule,25,9)

    def test_no_readout(self):
        r = dict(eligible=False,raw="Unverified",pre_base=False,pre_new=False,
                 base=False,new=False,base_alert=False,new_alert=False,pc_flag=True,drift=14,
                 semantic=None,profile=None,scores={})
        out = audit.replay(r,self.doc["rule"],25,9)
        self.assertTrue(out["abstain"])
        self.assertFalse(out["new_alert"])


if __name__ == "__main__":
    unittest.main()
