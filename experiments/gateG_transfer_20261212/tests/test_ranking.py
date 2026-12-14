"""Offline checks for the loss-matched analysis. Only synthetic ranking inputs."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import audit
import freeze
import ranking


def example(genuine, fake, missing=False):
    def row(value):
        return dict(base=value is not None, eligible=value is not None, score=value)
    unit = {c:row(None) for c in ranking.GENUINE}
    unit["clean"] = row(genuine)
    unit["s150"] = row(fake)
    if missing:
        unit["blur3"] = dict(base=True,eligible=False)
    return unit


class RankingTests(unittest.TestCase):
    def test_ties(self):
        out = ranking.compare([example(1,1),example(2,0),example(3,1)],lambda x:x["score"],1)
        self.assertEqual(out["loss_budget"]["0"]["survivors"],2)
        self.assertEqual(out["zero_survivor_loss"]["loss"],1)
        self.assertEqual(out["zero_survivor_loss"]["survivors"],0)
        self.assertEqual(out["separated"],2)
        self.assertEqual(out["global_gap"],0)

    def test_missing(self):
        out = ranking.compare([example(1,None,True),example(None,0)],lambda x:x["score"],1)
        self.assertEqual((out["n_paired"],out["forced_loss"],out["n_scored"]),(0,1,1))
        self.assertEqual(out["fixed"]["loss"],0)

    def test_results(self):
        for count in (20,23):
            file = ROOT/f"ranking{count}.json"
            doc = json.loads(file.read_bytes())
            screen = json.loads((ROOT/f"screen{count}.json").read_bytes())
            self.assertEqual(doc["script"],freeze.digest(ROOT/"ranking.py"))
            self.assertEqual(doc["plan"],audit.PLAN)
            self.assertEqual(doc["source_hashes"],{str(u["index"]):u["sha"] for u in screen["units"]})
            self.assertEqual(doc["local_to_plan"],[u["index"] for u in screen["units"]])
            self.assertEqual(doc["local_to_plan"],list(range(20)) if count==20 else [*range(21),22,23])
            s = screen["completed"]["totals"]
            base = s["clean"]["base"]+s["dist9"]["base"]
            for name,x in doc["results"].items():
                self.assertEqual(x["G"]["n_scored"],base)
                self.assertEqual(x["G"]["n_base_forgery"],s["s150"]["base"])
                for g in ("G","D"):
                    r = x[g]
                    self.assertEqual(r["n_paired"],r["separated"]+len(r["violations"]))
                    self.assertEqual(r["zero_survivor_loss"]["survivors"],0)
                    prev = r["n_base_forgery"]
                    for k,v in r["loss_budget"].items():
                        self.assertLessEqual(v["loss"],int(k))
                        self.assertLessEqual(v["survivors"],prev)
                        prev = v["survivors"]
            fixed = doc["results"]["two_state"]["G"]["fixed"]
            self.assertEqual(fixed["loss"],base-s["clean"]["source_only"]-s["dist9"]["source_only"])
            self.assertEqual(fixed["survivors"],s["s150"]["source_only"])


if __name__ == "__main__":
    unittest.main()
