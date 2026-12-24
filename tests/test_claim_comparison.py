"""Recount the common 32 prompts, keeping aggregate-only baselines separate."""

import hashlib
import json
import os
import unittest
from pathlib import Path

from experiments import claim_pairs
from experiments.claim_bounds import DATA

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "ClaimBind_v51": "ClaimBind v5.1",
    "SemBind_ICML26": "SemBind GS++（50% 掩码）",
    "SemBind_FullMask_ICML26": "SemBind GS++（100% 掩码）",
    "SEAL_ICCV25": "SEAL",
    "Tripwire_AppD": "Tripwire-WM（单编码器复现）",
}
CLAIM = "ClaimBind_v51"
EDIT_BASELINES = ("SemBind_FullMask_ICML26", "SEAL_ICCV25")


def intersection(n, counts):
    """Bounds when the overlap of the pass sets was not archived."""
    return max(0, sum(counts) - (len(counts) - 1) * n), min(counts)


def interval(low, high):
    return str(low) if low == high else f"{low}–{high}"


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = json.loads((ROOT / "reports/paired/shared32.json").read_bytes())
        cls.normal = cls.panel["conditions"]
        cls.n = cls.panel["n"]
        cls.claim = {s: {} for s in cls.panel["claimbind"]["sources"]}
        for record in claim_pairs.read():
            if record["source"] in cls.claim:
                cls.claim[record["source"]][record["task"]] = record["full"]
        cls.kept = [r for r in cls.claim.values() if all(r[t] for t in cls.normal)]
        cls.external = {k: v for a in cls.panel["archives"] for k, v in a["wm"].items()}
        archive = DATA / "claimbind_v6_diffusion_sota_summary.json"
        cls.edits = json.loads(archive.read_bytes())["head_to_head_test32"]
        cls.home = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        cls.detail = (ROOT / "docs/paired.md").read_text(encoding="utf-8").splitlines()

    def test_shared_panel(self):
        self.assertEqual(self.n, 32)
        self.assertEqual(self.normal, ["Clean", "JPEG25", "Blur3", "Resize0.75"])
        self.assertEqual(hashlib.sha256(claim_pairs.DEFAULT.read_bytes()).hexdigest(),
                         self.panel["claimbind"]["decisions_sha256"])
        self.assertEqual(len(self.claim), self.n)
        self.assertEqual(sorted(self.claim), self.panel["claimbind"]["sources"])
        self.assertEqual(set(self.external), set(LABELS) - {CLAIM})
        self.assertEqual(set(self.edits), {CLAIM, *EDIT_BASELINES})
        for condition, saved in self.edits[CLAIM].items():
            self.assertEqual(saved["n"], self.n)
            self.assertEqual(sum(r[condition] for r in self.claim.values()), saved["full_pass"])
        self.assertEqual([s for s, r in self.claim.items() if r["JPEG25"] and not r["Clean"]], ["S08"])

    def test_normal_processing(self):
        counts = [sum(r[t] for r in self.claim.values()) for t in self.normal]
        self.assertEqual(self.home.count(row(LABELS[CLAIM], *counts, len(self.kept))), 1)
        for method, counts in self.external.items():
            self.assertEqual(len(counts), len(self.normal))
            self.assertTrue(all(type(c) is int and 0 <= c <= self.n for c in counts))
            bounds = interval(*intersection(self.n, counts))
            self.assertEqual(self.home.count(row(LABELS[method], *counts, bounds)), 1)

    def test_edit_attempts(self):
        for method, saved in self.edits.items():
            field = "full_pass" if method == CLAIM else "pass"
            if method != CLAIM:
                self.assertEqual(saved["Clean"]["pass"], self.external[method][0])
            for point in saved.values():
                self.assertEqual(point["n"], self.n)
                self.assertTrue(0 <= point[field] <= self.n)
            counts = [saved[t][field] for t in claim_pairs.EDITS]
            self.assertEqual(self.home.count(row(LABELS[method], *counts)), 1)

    def test_joint_counts(self):
        labels = ("前景改色", "扩散改色", "扩散换物", "移除物体")
        for label, t in zip(labels, claim_pairs.EDITS, strict=True):
            counts = [sum(not r[t] for r in self.kept)]
            for method in EDIT_BASELINES:
                accepted = self.edits[method][t]["pass"]
                bounds = intersection(self.n, [*self.external[method], self.n - accepted])
                counts.append(interval(*bounds))
            self.assertEqual(self.detail.count(row(label, *counts)), 1)

    def test_replay_sensitivity(self):
        # The full replay suite independently reproduces this summary from replay.csv.
        saved = json.loads((ROOT / "reports/paired/replay_results.json").read_bytes())
        diff = saved["matches"]["replay"]
        self.assertEqual(diff["changed"], [["S50", "JPEG25", 3]])
        self.assertEqual(diff["cells"]["01"], 1)
        self.assertEqual(diff["cells"].get("10", 0), 0)
        again = {s: dict(r) for s, r in self.claim.items()}
        for s, t, _ in diff["changed"]:
            self.assertEqual(again[s][t], 0)
            again[s][t] = 1
        kept = [r for r in again.values() if all(r[t] for t in self.normal)]
        self.assertEqual((len(self.kept), len(kept)), (28, 29))
        self.assertEqual([sum(not r[t] for r in kept) for t in claim_pairs.EDITS], [27, 9, 19, 27])

    def test_baseline_records(self):
        # An optional second checkout allows validation against the original files.
        directory = os.environ.get("WATERMARK3_ROOT")
        if not directory:
            self.skipTest("Set WATERMARK3_ROOT to compare the pinned upstream summaries")
        for item in self.panel["archives"]:
            raw = (Path(directory) / item["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), item["sha256"])
            data = json.loads(raw)
            if item["section"]:
                data = data[item["section"]]
            for method, counts in item["wm"].items():
                records = data[method]["test32"]
                self.assertEqual([records[t]["n"] for t in self.normal], [self.n] * len(self.normal))
                self.assertEqual([records[t]["wm"] for t in self.normal], counts)
