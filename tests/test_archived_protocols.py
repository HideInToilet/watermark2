import hashlib
import json
from pathlib import Path
import re
import unittest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
F = EXPERIMENTS / "gateF_trajectory_20261212"


class ArchivedProtocolTests(unittest.TestCase):
    def test_paired_utility_screen(self):
        result = json.loads((F / "results.json").read_bytes())
        self.assertEqual(result["scope"], "retrospective")
        self.assertIs(result["partial"], False)
        contrasts = result["partial_minus"]
        comparators = {"semantic", "appd_matched92", "endpoint", "unkeyed"}
        for endpoint in ("clean", "dist9"):
            self.assertEqual(set(contrasts[endpoint]), comparators)
            for row in contrasts[endpoint].values():
                self.assertEqual(len(row["block_deltas"]), 8)
                self.assertLessEqual(row["interval"][0], row["difference"])
                self.assertLessEqual(row["difference"], row["interval"][1])
        retained = {c for c in comparators if all(contrasts[e][c]["interval"][0] >= -.05
                                                  for e in ("clean", "dist9"))}
        self.assertEqual(retained, set())

    def test_transfer_pins(self):
        pins = re.findall("[a-f0-9]{64}", (F / "transfer_protocol.md").read_text(encoding="utf8"))
        files = ["probe.py", "frozen.json", "veto.py", "panel.py", "transfer.py"]
        self.assertEqual(pins, [hashlib.sha256((F / f).read_bytes()).hexdigest() for f in files])

    def test_expansion_gate(self):
        path = EXPERIMENTS / "local_semantics_phase3_20261120/pilot_decision.json"
        pilot = json.loads(path.read_bytes())
        self.assertEqual((pilot["legal_total"], pilot["replacement_total"]), (60, 4))
        self.assertIs(pilot["expand"], pilot["legal_C"] >= 54 and
                      pilot["replacement_A"] - pilot["replacement_C"] >= 2)
