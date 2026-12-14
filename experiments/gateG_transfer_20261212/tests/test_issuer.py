"""Offline audit of issuer selection, fresh cases and the PC tradeoff."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import audit
import freeze
import fresh8
import issuer_audit as a
import pc_ablation


def read(name):
    return json.loads((ROOT/name).read_bytes())


class IssuerTests(unittest.TestCase):
    def test_retry(self):
        calls = []
        def retry():
            calls.append(True)
            return 12
        self.assertEqual(fresh8.select(10,10,retry),(False,None))
        self.assertFalse(calls)
        self.assertEqual(fresh8.select(9,10,retry),(True,12))
        self.assertEqual(fresh8.select(9,13,retry),(False,12))
        self.assertEqual(len(calls),2)
        with self.assertRaises(ValueError):
            fresh8.select(9,13,lambda:float("nan"))

    def test_archive(self):
        doc = read("issuer.json")
        self.assertEqual(doc["script"],freeze.digest(ROOT/"issuer_audit.py"))
        r = a.retrospective()
        self.assertEqual(r,doc["archive"])
        self.assertEqual(r["triggered"],[7,17,23])
        self.assertEqual(r["changed"],r["triggered"])
        for c,expected in (("dist9",[161,161,178,178]),("clean",[20,20,23,23]),
                           ("s150",[18,0,16,0]),("s151",[19,0,17,0])):
            self.assertEqual([r["totals"][c][k] for k in a.ARMS],expected)
        self.assertEqual(r["totals"]["dist9"]["lost"],0)

    def test_complete_fresh(self):
        d = read("issuer.json")
        self.assertEqual(a.prospective(d["records"]),d["fresh"])
        self.assertFalse(d["fresh"]["triggered"])
        for c,n in (("clean",7),("erasing25",6)):
            self.assertEqual([d["fresh"]["totals"][c][k] for k in a.ARMS],[n]*4)
        for field in ("changed","key","seed","missing"):
            r = copy.deepcopy(d["records"])
            if field=="changed":
                r[0]["changed"]=True
            elif field=="key":
                r[0]["identity"]["key_sha"]=r[1]["identity"]["key_sha"]
            elif field=="seed":
                r[0]["rows"]["original"]["clean"]["pc_seed"]+=1
            else:
                r.pop()
            with self.assertRaises(ValueError):
                a.prospective(r)

    def test_masks(self):
        d = read("pc_ablation.json")
        self.assertEqual(d["script"],freeze.digest(ROOT/"pc_ablation.py"))
        self.assertEqual(d["plan"],audit.PLAN)
        for arm,body in d["carriers"].items():
            ref = freeze.load(ROOT.parent/"gateF_trajectory_20261212"/(arm+"_veto.json"),pc_ablation.REF[arm])
            table = body["conditions"]
            self.assertEqual(set(table),set(ref["results"])-{"dist9"})
            for c,row in table.items():
                masks = {k:int(r["mask"],16) for k,r in row.items()}
                for k,n in masks.items():
                    self.assertEqual(n.bit_count(),row[k]["n"])
                self.assertEqual(row["original"]["mask"],ref["results"][c]["base"]["mask"])
                self.assertEqual(masks["both"],masks["no_pc"] & masks["replay"])
                self.assertEqual(masks["recovered"],masks["no_pc"] & ~masks["both"])
                self.assertEqual(masks["no_pc"] & ~masks["semantic"],0)
            self.assertEqual(sum(table[c]["recovered"]["n"] for c in audit.EDITS),
                             33 if arm=="appd" else 47)
            recovered = [table["pgd_"+str(n)]["recovered"] for n in (2,4,8,12)]
            self.assertEqual(sum(r["n"] for r in recovered),0 if arm=="appd" else 4)
            if arm=="dct":
                self.assertEqual(len({r["mask"] for r in recovered}),2)
