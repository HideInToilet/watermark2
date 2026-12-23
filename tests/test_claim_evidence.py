"""Check the counts, reuse and denominators in the archived 64-source comparison."""
import csv
import json
import unittest
from pathlib import Path

from experiments import claim_ordinary, claim_pairs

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
        base = ROOT / "reports" / "legacy" / "run_v5_1_forensic" / "claimbind_v5_summary.json"
        extra = ROOT / "reports" / "legacy" / "run_v6_diffusion_sota" / "claimbind_v6_diffusion_sota_summary.json"
        cls.v5 = json.loads(base.read_bytes())
        cls.v6 = json.loads(extra.read_bytes())

    def test_payload_table(self):
        root = ROOT / "reports" / "legacy"
        table = (root / "README.md").read_text(encoding="utf-8").splitlines()
        for version in ("1", "2", "3", "4", "5.1"):
            with self.subTest(version=version):
                path, = root.glob(f"run_v{version.replace('.', '_')}_*/*_summary.json")
                record = json.loads(path.read_bytes())
                if version in ("1", "2"):
                    self.assertEqual(record["protocol"]["draft_steps"], 15 if version == "1" else 25)
                    stats, label = record["arms"]["draft15"], "全局 32 位＋局部 32 位"
                    fields = ("exact_cert", "full_vlm_pass")
                else:
                    stats, label = record["test64"], "局部 32 位"
                    fields = ("exact_l32", "full_pass")
                pair = [stats[k] for k in ("Clean", "JPEG25")]
                self.assertEqual([r["n"] for r in pair], [64, 64])
                values = " | ".join(str(r[k]) for k in fields for r in pair)
                row = f"| [v{version}]({path.relative_to(root).as_posix()}) | {label} | {values} |"
                self.assertEqual(table.count(row), 1)

    def test_reuse(self):
        self.assertEqual(self.v5["frozen_rho_global_th"], self.v6["frozen_rho_th"])
        for name in ("Clean", "JPEG25", "RealisticRecolor", "ObjectRemoval"):
            self.assertEqual(self.v5["test64"][name], self.v6["claimbind_test64"][name])

    def test_effects(self):
        lines = (ROOT / "docs" / "paired.md").read_text(encoding="utf-8").splitlines()
        for condition, cname in COLUMNS.items():
            data = self.v6["claimbind_test64"][condition]
            self.assertEqual(lines.count(row(cname, data)), 1)
            p = self.v6["head_to_head_test32"]["ClaimBind_v51"][condition]
            self.assertEqual(p["n"], 32)
            self.assertTrue(0 <= data["full_pass"] - p["full_pass"] <= 32)
        for name, expected in (("BlackBoxImprint", (0, 0, 16)), ("RepromptSD21", (1, 1, 32))):
            p = self.v5["test64"][name]
            self.assertEqual((p["g_pass"], p["full_pass"], p["n"]), expected)

    def test_archived_tables(self):
        paired = ROOT / "reports" / "paired"
        self.assertEqual(json.loads((paired / "ordinary.json").read_bytes()), json.loads(json.dumps(claim_ordinary.study())))
        self.assertEqual(claim_pairs.read(), claim_pairs.read(reports=paired.parent / "legacy"))
        labels = {**COLUMNS, "JPEG90": "JPEG 90", "Blur3": "高斯模糊", "Resize0.75": "缩放至 75%"}
        with (paired / "conditions.csv").open(encoding="utf-8-sig", newline="") as source:
            table = list(csv.DictReader(source))
        self.assertCountEqual([r["条件"] for r in table], labels.values())
        for key, label in labels.items():
            item = next(r for r in table if r["条件"] == label)
            source = self.v6["claimbind_test64"].get(key) or self.v5["test64"][key]
            for name, field in (("来源数", "n"), ("全局通过", "g_pass"), ("完整通过", "full_pass"),
                                ("明确冲突", "contradicted"), ("局部32位完整读回", "exact_l32")):
                self.assertEqual(item[name], str(source.get(field, "")), (key, field))
            self.assertEqual(int(item["额外拒绝"]), source["g_pass"] - source["full_pass"])

    def test_invalid_aggregation(self):
        for n, g, f in ((32, 28, 25), (64, 41, 44), (64, 65, 56)):
            with self.assertRaises(ValueError):
                row("test", dict(n=n, g_pass=g, full_pass=f))


if __name__ == "__main__":
    unittest.main()
