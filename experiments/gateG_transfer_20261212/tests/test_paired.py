"""Offline invariants for paired forgery, geometry witnesses, and sign preservation."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import audit
import freeze
import geometry_analysis as geo
import paired_audit as paired
import sign_floor


def read(name):
    return json.loads((ROOT/name).read_bytes())


class RankTests(unittest.TestCase):
    def test_ranks(self):
        self.assertEqual(geo.compare([0,2],[1,2]),dict(auc=.375,gap=-2,survive=2))
        with self.assertRaises(ValueError):
            geo.compare([float("nan")],[0])

    def test_triangles(self):
        pts = dict(a=(0,1),b=(1,0),c=(0,0),d=(2,0))
        self.assertIsNotNone(geo.witness(pts,(.1,.2)))
        for p in [(0,0),(1.,1.),(.5,0),(0,-.2)]:
            self.assertIsNone(geo.witness(pts,p))

    def test_measurements(self):
        data = read("geometry8.json")
        impl = ROOT.parents[1]/"scripts/defense/geometry.py"
        self.assertEqual(freeze.digest(impl),data["geometry"])
        result = geo.analyze(data)
        self.assertEqual(result,read("geometry_summary.json"))
        self.assertEqual(result["missing"],[[1,"jpeg25"],[4,"jpeg25"]])
        self.assertLess(result["max_score_drift"],.03)
        subset = result["blind_base"]
        self.assertEqual((subset["genuine"],subset["forged"]),(17,5))
        self.assertEqual(len(subset["dominated"]),5)
        self.assertEqual(len(subset["interior"]),4)
        self.assertEqual(subset["scores"]["two_state"]["survive"],0)
        data["rows"].pop()
        with self.assertRaises(ValueError):
            geo.analyze(data)

    def test_certificates(self):
        data = read("geometry8.json")["rows"]
        result = read("geometry_summary.json")
        for key in ("actual_all","actual_common","blind_common","actual_base","blind_base"):
            mode,scope = key.split("_")
            selected = {str(r["index"])+"_"+r["condition"]:r[mode] for r in data
                        if scope=="all" or (scope=="base" and r["base"]) or
                        (scope=="common" and r["blind"] is not None)}
            for i,proof in result[key]["interior"].items():
                self.assertTrue(all("s150" not in k for k in proof["ids"]))
                self.assertGreater(min(proof["weights"]),0)
                self.assertAlmostEqual(sum(proof["weights"]),1.)
                for m in ("lspd","gcos"):
                    expected = sum(w*selected[k][m] for k,w in zip(proof["ids"],proof["weights"],strict=True))
                    self.assertAlmostEqual(expected,selected[i+"_s150"][m],places=10)
            for i,k in result[key]["dominated"].items():
                self.assertNotIn("s150",k)
                self.assertGreaterEqual(selected[i+"_s150"]["gcos"],selected[k]["gcos"])
                self.assertLessEqual(selected[i+"_s150"]["lspd"],selected[k]["lspd"])

    def test_export(self):
        doc = read("geometry_comparison.export.json")
        self.assertEqual(doc["provenance"]["code"],freeze.digest(ROOT/"plot_geometry.py"))
        self.assertEqual(doc["provenance"]["sha"],freeze.digest(ROOT/"geometry8.json"))
        for f in doc["outputs"]:
            self.assertEqual(f["sha256"],freeze.digest(ROOT/f["path"]))


class ProjectionTests(unittest.TestCase):
    def test_minimum(self):
        a,b = np.array([1.,2.]), np.array([8.,.5])
        h = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
        x,_ = sign_floor.closest(a,b,[True,False],h.dot,h.dot)
        np.testing.assert_allclose(x,[2.75,.25],atol=1e-7)
        with self.assertRaises(ValueError):
            sign_floor.closest(a,-b,[True,False],h.dot,h.dot)
        with self.assertRaises(ArithmeticError):
            sign_floor.closest(a,b,[True,False],h.dot,h.dot,limit=1)

    def test_no_sign_flips(self):
        doc = read("sign_floor.json")
        self.assertEqual(doc["script"],freeze.digest(ROOT/"sign_floor.py"))
        self.assertEqual(doc["audit"],paired.BINDING)
        ref = read("binding_audit.json")["projected"][1:]
        for r,src in zip(doc["rows"],ref,strict=True):
            self.assertEqual(r["source_sha"],src["source_sha"])
            self.assertEqual(r["index"],src["index"])
            self.assertEqual(r["constrained"]["sign_errors"],0)
            self.assertEqual(r["fp16"]["sign_errors"],0)
            self.assertLess(r["constrained"]["low_error"],1e-8)
            self.assertGreater(r["constrained"]["target_error"],r["projected"]["target_error"])
            self.assertEqual(set(r["rows"]),{"clean","jpeg25","blur3","median7"})
            for c,v in r["rows"].items():
                row = v["decision"]
                self.assertEqual(v["seed"],900000+20*(6000+r["index"])+audit.CONDITIONS.index(c))
                self.assertEqual(row["pc_flag"],v["drift"]>paired.PC)
                self.assertEqual(row["accepted"],v["raw"]=="Watermarked" and not row["pc_flag"]
                                 and row["geometry"]>=src["cutoff"])


class PairedTests(unittest.TestCase):
    def test_union_bound(self):
        self.assertIsNone(paired.paired_upper(0,0))
        self.assertIsNone(paired.paired_upper(4,4))
        self.assertGreater(paired.paired_upper(0,301),.01)
        self.assertLess(paired.paired_upper(0,302),.01)
        self.assertGreater(paired.paired_upper(1,302),.01)
        with self.assertRaises(ValueError):
            paired.paired_upper(3,2)

    def test_paired_replay(self):
        doc = read("paired_imprint.json")
        self.assertEqual(doc["script"],freeze.digest(ROOT/"paired_audit.py"))
        self.assertEqual(paired.replay(doc["records"]),doc["summary"])
        for entry,prov,file in zip(doc["records"],doc["provenance"],doc["files"],strict=True):
            self.assertEqual(prov["key_sha256"],entry["key_sha"])
            self.assertEqual(len(bytes.fromhex(file)),32)
            self.assertEqual(prov["pos_list"],[0])
        for mutation in ("png","score","seed"):
            changed = copy.deepcopy(doc["records"])
            if mutation=="png":
                changed[0]["fidelity"]["sha256_s150"]=changed[0]["old_fidelity"]["sha256_s150"]
            elif mutation=="score":
                changed[0]["rows"]["clean"]["after"]["scores"]["two_state"]+=1
            else:
                changed[0]["rows"]["s151"]["after"]["pc_seed"]+=1
            with self.assertRaises(ValueError):
                paired.replay(changed)
