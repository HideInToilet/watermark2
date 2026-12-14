"""Recompute the decisions and compare paired update energies without a GPU."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import freeze
import projected
import rebind
import two_state


def read(name):
    return json.loads((ROOT/name).read_bytes())


class BindingTests(unittest.TestCase):
    def test_bounded_policy(self):
        image = np.array([1,1])
        for first in (0,1,2,3):
            calls = []
            def generate(bits):
                calls.append(bits.copy())
                return bits+1
            output,step,path = rebind.choose(image,np.zeros(2),lambda x:x,generate,
                                            lambda a,b:b[0]-1,first)
            self.assertEqual(step,first if first<3 else 0)
            self.assertEqual(len(calls),min(first,2))
            self.assertEqual(len(path),len(calls)+1)
            np.testing.assert_array_equal(output,image+step)
        with self.assertRaises(ValueError):
            rebind.choose(image,image,lambda x:x,generate,lambda a,b:np.nan,0)

    def test_energy(self):
        a = np.array([0.,1.,2.])
        b = np.array([9.,4.,6.])
        updates = projected.variants(a,b,np.array([39.,40.,47.]))
        np.testing.assert_array_equal(updates["projected"],[0.,4.,6.])
        self.assertAlmostEqual(np.linalg.norm(updates["matched"]-a),5.)
        for v in projected.variants(a,a,np.zeros_like(a)).values():
            np.testing.assert_array_equal(v,a)

    def verify(self,r,th):
        decision = (r["eligible"] and not r["pc_flag"] and r["semantic"] >= th
                    and r["geometry"]>=two_state.CUTOFF)
        self.assertEqual(r["accepted"],decision)

    def test_bound_replays(self):
        diag = freeze.load(ROOT/"diagnostic.json",rebind.DIAG)
        rows = read("rebind4.json")
        self.assertEqual(tuple(r["index"] for r in rows),rebind.CASES)
        for source,r in zip(diag["rows"],rows,strict=True):
            self.assertEqual(r["script"],freeze.digest(ROOT/"rebind.py"))
            self.assertEqual(r["source_sha"],source["source_sha"])
            self.assertEqual(r["threshold"],diag["threshold"])
            self.assertEqual(r["cutoff"],two_state.CUTOFF)
            scores = r["trajectory"]
            self.assertEqual(scores[0]["score"],source["original"])
            self.assertEqual([s["step"] for s in scores],list(range(len(scores))))
            self.assertLessEqual(len(scores),3)
            self.assertTrue(all(s["score"] < r["threshold"] for s in scores[:-1]))
            self.assertEqual(r["selected_step"],len(scores)-1 if scores[-1]["score"]>=r["threshold"] else 0)
            for item in r["rows"].values():
                for verdict in item.values():
                    self.verify(verdict,r["threshold"])

    def test_projection_replays(self):
        audit = read("binding_audit.json")
        self.assertEqual(audit["script"],freeze.digest(ROOT/"binding_audit.py"))
        for r,trial in zip(audit["projected"],read("rebind4.json"),strict=True):
            self.assertEqual(r["source_sha"],trial["source_sha"])
            self.assertEqual(r["script"],freeze.digest(ROOT/"projected.py"))
            self.assertEqual(r["radius"],projected.RADIUS)
            self.assertEqual(r["threshold"],trial["threshold"])
            rows = r["rows"]
            self.assertAlmostEqual(rows["projected"]["delta_norm"],rows["matched"]["delta_norm"])
            if len(trial["trajectory"])>1:
                self.assertAlmostEqual(rows["full"]["known_score"],trial["trajectory"][1]["score"])
            for case in rows.values():
                self.verify(case["blind"],r["threshold"])

    def test_scalar_obstruction(self):
        table = read("binding_audit.json")["neutral"]
        archive = read("archive.json")["results"]
        self.assertEqual(set(table),set(archive)-{"dist9"})
        for k,row in table.items():
            self.assertEqual(row["fixed"],archive[k]["source"]["post"])
            self.assertEqual(row["zero"],row["fixed"]+len(row["extra"]))
        clean = table["clean"]["extra"]
        forgery, = table["reprompt_sd15"]["extra"]
        self.assertTrue(clean)
        self.assertGreater(forgery["semantic"],max(r["semantic"] for r in clean))

    def test_paired_reprompt(self):
        import paired_reprompt
        ref = read("binding_audit.json")["projected"][1:]
        rows = read("paired_reprompt.json")
        self.assertEqual([r["index"] for r in rows],list(rebind.CASES[1:]))
        for r,src in zip(rows,ref,strict=True):
            self.assertEqual(r["script"],freeze.digest(ROOT/"paired_reprompt.py"))
            self.assertEqual(r["protocol"],paired_reprompt.PROTOCOL)
            self.assertEqual(r["source_sha"],src["source_sha"])
            self.assertEqual(r["projected"],src["rows"]["projected"]["png"])
            self.assertNotEqual(r["original"],r["projected"])
            self.assertEqual(set(r["rows"]),{"sd15","sd21"})
            for pair in r["rows"].values():
                self.assertEqual(set(pair),{"original","projected"})
                self.assertEqual(pair["original"]["pc_seed"],pair["projected"]["pc_seed"])
                for rec in pair.values():
                    decision = rec["decision"]
                    self.assertEqual(decision["pc_flag"],rec["drift"]>9.12)
                    self.verify(decision,src["threshold"])
                    self.assertFalse(decision["accepted"] and not rec["base"])

    def test_edited_releases(self):
        import audit
        import projected_edits
        results = read("projected_edits.json")
        ref = freeze.load(ROOT/"binding_audit.json", projected_edits.AUDIT)
        units = {x["index"]:x for x in read("screen23.json")["units"]}
        self.assertEqual([r["index"] for r in results],list(rebind.CASES[1:]))
        for r,src in zip(results,ref["projected"][1:],strict=True):
            i = r["index"]
            self.assertEqual(r["script"],freeze.digest(ROOT/"projected_edits.py"))
            self.assertEqual(r["audit"],projected_edits.AUDIT)
            self.assertEqual(r["png"],src["rows"]["projected"]["png"])
            self.assertEqual(units[i]["sha"],src["source_sha"])
            self.assertEqual(set(r["rows"]),set(audit.EDITS))
            for c,item in r["rows"].items():
                self.assertEqual(item["before"]["accepted"],units[i]["decisions"][c]["source_only"])
                self.assertEqual(item["pc_seed"],900000+20*(6000+i)+audit.CONDITIONS.index(c))
                self.assertEqual(item["after"]["pc_flag"],item["drift"]>9.12)
                for k in ("before","after"):
                    self.verify(item[k],src["threshold"])
