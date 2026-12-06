from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

from PIL import Image

from test_gateC_reconciler import SyntheticGate, altered, gate
import render_gateC_tables as render


class TestGateCPaperRenderer(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.fixture = SyntheticGate(cls.root)

    def test_full_audited_report_renders_all_tables_and_both_figures(self):
        report = self.fixture.reconcile()
        self.assertEqual(report["status"], "AUDIT_PASSED", report["diagnostics"])
        src, dest = self.root / "audited.json", self.root / "paper"
        gate.write_report(src, report)
        self.assertEqual(render.main(["--report", str(src), "--out-dir", str(dest)]), 0)
        markdown = (dest / "tables.md").read_text(encoding="utf-8")
        tex = (dest / "tables.tex").read_text(encoding="utf-8")
        for text in ("Table 1.", "Table 2A.", "Table 2B.", "Table 2C.", "Table 2D.", "Table 2E.",
                     "Table 3A.", "Table 3B.", "Table 4A.", "Table 4B.", "Registry q999", "Bare GS++",
                     "App. D aux. 99.5%", "Reprompt SD1.5", "ScrubQ25", "151", "COCO-20 Hamming",
                     "8.00 / 2.00 (64b)", "0.1497%", "Clopper-Pearson", "conditional on the five"):
            self.assertIn(text, markdown)
        self.assertIn(r"\begin{longtable}", tex)
        self.assertIn(r"95\%", tex)
        self.assertIn(r"BA \textgreater{} 181/256", tex)
        tables = render.table_core(report) + render.table_imprint(report) + render.table_c2(report)
        self.assertEqual(len(tables[0][-1]), 275)
        auxiliary_imprint = [row for row in tables[1][-1] if row[4] == "App. D aux. 99.5%"]
        self.assertEqual(len(auxiliary_imprint), 6)
        self.assertEqual({(row[2], row[3]) for row in auxiliary_imprint},
                         {("150", "Plain"), ("150", "VAE100"), ("151", "Plain")})
        self.assertEqual(len(tables[4][-1]), 60)
        self.assertEqual(len(tables[6][-1]), 12)
        for name in ("figure_paired_blocks", "figure_c2_eps"):
            self.assertTrue((dest / f"{name}.pdf").read_bytes().startswith(b"%PDF"))
            with Image.open(dest / f"{name}.png") as image:
                self.assertGreater(image.width, 2500)
                self.assertAlmostEqual(image.info["dpi"][0], 450, places=1)
                image.verify()
        self.assertIn("COCO-20", (dest / "figure_notes.md").read_text(encoding="utf-8"))

    def test_blocked_audit_writes_no_outputs(self):
        with altered(self.fixture.logs / "GPU3_ALL_DONE"):
            report = self.fixture.reconcile()
        self.assertEqual(report["status"], "BLOCKED_BY_AUDIT")
        src, dest = self.root / "blocked.json", self.root / "blocked-paper"
        gate.write_report(src, report)
        self.assertEqual(render.main(["--report", str(src), "--out-dir", str(dest)]), 1)
        self.assertFalse(dest.exists())

    def test_incomplete_scope_and_malformed_full_report_write_no_outputs(self):
        src, dest = self.root / "wrong-scope.json", self.root / "wrong-scope-paper"
        report = self.fixture.reconcile(scope="c1-c3")
        gate.write_report(src, report)
        self.assertEqual(render.main(["--report", str(src), "--out-dir", str(dest)]), 1)
        self.assertFalse(dest.exists())
        report.update(scope="full", required_stages=["C1", "C2", "C3"])
        src.write_text(json.dumps(report), encoding="utf-8")
        self.assertEqual(render.main(["--report", str(src), "--out-dir", str(dest)]), 1)
        self.assertFalse(dest.exists())
