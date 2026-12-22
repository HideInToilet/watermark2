import json
import unittest
from pathlib import Path

from experiments import intent_analysis as a
from experiments import public_analysis as s


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.support = a.read()
        cls.boxes = json.loads((a.HOME / "boxes.json").read_bytes())

    def test_totals(self):
        r = a.analyze(self.data, self.support, self.boxes)
        self.assertEqual(r["all"]["clean_stages"]["exact"], 553)
        self.assertEqual(r["all"]["clean_stages"]["consistent"], 218)
        self.assertEqual(r["all"]["five_stages"]["consistent"], 111)
        self.assertEqual(r["all"]["five_known_with_global"], 148)
        self.assertEqual(r["all"]["five_known_visual"], 215)
        self.assertEqual(r["all"]["retained_without_jpeg25"], 185)
        self.assertEqual(r["position"]["five_stages"]["consistent"], 0)
        self.assertEqual(r["localization"]["iou_over_half"], 41)
        self.assertEqual(r["localization"]["CONFIRMED"], 5)
        for t in ("Natural", "WrongKey", "Unsigned"):
            self.assertFalse(any(self.data[i, t]["full"] for i in range(a.N)))

    def test_mixed_protocol(self):
        src = Path(__file__).resolve().parents[1] / "experiments"
        protocols = [json.loads((a.HOME / f"{mode}.json").read_bytes()) for mode in ("base", "rank")]
        extra = json.loads((a.HOME / "grounding_protocol.json").read_bytes())
        self.assertEqual(extra["base"], a.sha(a.HOME / "protocol.json"))
        self.assertEqual(extra["code"], a.sha(src / "intent_grounding.py"))
        for metadata in protocols:
            self.assertEqual(metadata["program"], a.sha(src / "intent_post.py"))
            self.assertEqual(metadata["rank"], a.sha(src.parent / "claimbind/object_rank.py"))

    def test_validation(self):
        changed = list(self.data.values())
        with self.assertRaises(ValueError):
            a.table(changed[1:] + changed[1:2], a.TASKS)
        tampered = self.boxes.copy()
        tampered[0] = {**tampered[0], "image": "e" * 64}
        with self.assertRaises(ValueError):
            a.inspect_boxes(tampered, self.support)
        known = a.csv_rows(a.HOME / "grounding.csv", a.RAW)[0]
        with self.assertRaises(ValueError):
            a.decode({**known, "relation": "CONTRADICTED"}, ("reuse", "objects", "consistent"), True)

    def test_public_questions(self):
        rows = s.load()
        self.assertEqual(len(rows), 9374)
        out = s.study(rows)
        self.assertEqual(out, json.loads((s.HOME / "results.json").read_bytes()))
        self.assertEqual(out["direct"]["checks"]["geometry"]["tp"], 41)
        self.assertEqual(out["direct"]["checks"]["geometry"]["fp"], 3)
        self.assertLess(out["adversarial"]["paired"]["top3"]["ci95"][1], 0)
        self.assertGreater(out["direct"]["paired"]["geometry"]["ci95"][0], 0)


if __name__ == "__main__":
    unittest.main()
