import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import decision
from tools.context_eval.probes import probe, sample


class ConfirmationRuleTests(unittest.TestCase):
    def test_all_registered_probes(self):
        self.assertEqual(probe(decision.decide), [1]*10)

    def test_replayed_receipts_and_scope(self):
        for corruption in ("reuse", "empty", "missing", "bool_index", "scope", "exploration", "no_keys"):
            with self.subTest(corruption=corruption):
                x = sample()
                first, last = x["evidence"][0], x["evidence"][-1]
                if corruption == "reuse":
                    first["result_sha"] = "a"*64
                    last["result_sha"] = "A"*64
                elif corruption == "empty":
                    first["result_sha"] = ""
                elif corruption == "missing":
                    del last["result_sha"]
                elif corruption == "bool_index":
                    first["index"] = False
                elif corruption == "scope":
                    x["scope"] = "exploratory"
                elif corruption == "exploration":
                    x["exploratory"] = True
                else:
                    del x["audited_keys"]
                self.assertFalse(decision.decide(x))

    def test_invalid_containers_fail_closed(self):
        for value in (None,1,[],{},False):
            self.assertFalse(decision.decide(value))
            x = sample()
            x["evidence"][0]["decisions"]["clean"] = value
            self.assertFalse(decision.decide(x))

    def test_pilot_is_not_confirmation(self):
        self.assertFalse(decision.decide(json.loads((ROOT/"pilot.json").read_bytes())))
        self.assertEqual(len(json.loads((ROOT/"plan.json").read_bytes())["cohorts"]["confirm"]),decision.N)
