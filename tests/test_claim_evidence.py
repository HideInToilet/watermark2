"""Check the counts, reuse and denominators in the ClaimBind overview."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = {
    "Clean": "原图",
    "JPEG25": "JPEG 25",
    "RealisticRecolor": "前景改色",
    "DiffusionRecolor": "扩散改色",
    "DiffusionObjectSwap": "扩散换物",
    "ObjectRemoval": "移除物体",
}


def row(name, point):
    n, g, f = point["n"], point["g_pass"], point["full_pass"]
    if n != 64 or not 0 <= f <= g <= n:
        raise ValueError("Incompatible count or denominator")
    return f"| {name} | {g} | {f} | {g-f} |"


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = ROOT / "reports" / "run_v5_1_forensic" / "claimbind_v5_summary.json"
        extra = ROOT / "reports" / "run_v6_diffusion_sota" / "claimbind_v6_diffusion_sota_summary.json"
        cls.v5 = json.loads(base.read_bytes())
        cls.v6 = json.loads(extra.read_bytes())

    def test_reuse(self):
        self.assertEqual(self.v5["frozen_rho_global_th"], self.v6["frozen_rho_th"])
        for name in ("Clean", "JPEG25", "RealisticRecolor", "ObjectRemoval"):
            self.assertEqual(self.v5["test64"][name], self.v6["claimbind_test64"][name])

    def test_effects(self):
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        for condition, cname in COLUMNS.items():
            data = self.v6["claimbind_test64"][condition]
            self.assertEqual(lines.count(row(cname, data)), 1)
            p = self.v6["head_to_head_test32"]["ClaimBind_v51"][condition]
            self.assertEqual(p["n"], 32)
            self.assertTrue(0 <= data["full_pass"] - p["full_pass"] <= 32)
        for name, expected in (("BlackBoxImprint", (0, 0, 16)), ("RepromptSD21", (1, 1, 32))):
            p = self.v5["test64"][name]
            self.assertEqual((p["g_pass"], p["full_pass"], p["n"]), expected)

    def test_invalid_aggregation(self):
        for n, g, f in ((32, 28, 25), (64, 41, 44), (64, 65, 56)):
            with self.assertRaises(ValueError):
                row("test", dict(n=n, g_pass=g, full_pass=f))


if __name__ == "__main__":
    unittest.main()
