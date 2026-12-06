import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from test_gateC_reconciler import c2, gate, png_bytes, read_json, sources_and_splits, write_bytes, write_json


class TestStageC2Preflight(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def cross_fixture(self, png=None, frozen=None):
        arm = gate.DCT
        protocol, splits = sources_and_splits()
        manifest = {"splits": splits}
        frozen = frozen or {
            "cal_sha256": "a" * 64, "manifest_sha256": "b" * 64, "arm_config_sha256": gate.ARM_CONFIG[arm],
            "key_sha256": {str(bid): str(bid) * 64 for bid in range(5)},
        }
        png = png if png is not None else png_bytes()
        cohort = gate.expected_cohort(frozen["manifest_sha256"], frozen["cal_sha256"])
        for bid in range(5):
            path = self.root / f"block_{bid}/arms/{arm}"
            sdir = path / "imprint_live/cross_imprint"
            release_rows, fidelity_rows = [], []
            positions = cohort["arms"][arm]["pos_list"]
            for p in range(20):
                s = protocol["sources"][bid * 20 + p]
                row = {"pos": p, "source_uid": s["uid"], "dataset": s["dataset"]}
                release = path / f"images/{p:02d}.png"
                write_bytes(release, png)
                release_rows.append({**row, "png_sha256": c2.file_sha256(release)})
                if p in positions:
                    imprint = sdir / f"{p:02d}_s150.png"
                    write_bytes(imprint, png)
                    fidelity_rows.append({
                        **row, "sha256_s150": c2.file_sha256(imprint), "sha256_s151": c2.file_sha256(imprint),
                        **{f"{metric}_{tag}": 0.1 for metric in gate.FID_METRICS for tag in gate.TAGS},
                    })
            write_json(path / "prep_meta.json", {"arm": arm, "block_id": bid, "n": 20, "rows": release_rows})
            provenance = {**frozen, "key_sha256": frozen["key_sha256"][str(bid)], "pos_list": positions,
                          "opt_precision": "bf16_channels_last_reentrant_tail2_lr001"}
            write_json(sdir / "imprint_fidelity.json", {
                "arm": arm, "block_id": bid, "stratum": "cross_imprint", "n_samples": len(positions),
                "pos_list": positions, "rows": fidelity_rows, "provenance": provenance,
            })
        return (self.root, arm, manifest, protocol, cohort, frozen), self.root / f"block_0/arms/{arm}"

    def test_valid_preflight_cross_checks_full_fidelity_and_returns_exact_coco(self):
        args, _ = self.cross_fixture()
        rows = c2.preflight_cross_cohort(*args)
        self.assertEqual([(row["block_id"], row["pos"]) for row in rows],
                         [(b, p) for b in range(5) for p in range(4)])
        self.assertEqual(rows[-1]["source_uid"], "source-83")
        self.assertTrue(all(row["dataset"] == "COCO" for row in rows))

    def test_missing_fidelity_rejects_even_with_images(self):
        args, path = self.cross_fixture()
        fidelity = path / "imprint_live/cross_imprint/imprint_fidelity.json"
        fidelity.unlink()
        self.assertTrue((fidelity.parent / "00_s150.png").exists())
        with self.assertRaisesRegex(FileNotFoundError, "imprint_fidelity.json"):
            c2.preflight_cross_cohort(*args)

    def test_release_digest_mismatch_is_rejected(self):
        args, path = self.cross_fixture()
        (path / "images/00.png").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch.*images"):
            c2.preflight_cross_cohort(*args)

    def test_imprint_digest_mismatch_is_rejected(self):
        args, path = self.cross_fixture()
        (path / "imprint_live/cross_imprint/00_s150.png").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch.*s150"):
            c2.preflight_cross_cohort(*args)

    def test_adversarial_cache_requires_matching_provenance_and_png_hash(self):
        path = self.root / "b0_k00.png"
        source = Image.new("RGB", (512, 512), (5, 50, 250))
        adv = Image.new("RGB", source.size, (3, 52, 248))
        provenance = {"pgd_config_sha256": "a" * 64, "imprint_sha256": "b" * 64, "eps_255": 2}
        source.save(path)
        self.assertIsNone(c2.load_cached_adversarial(path, provenance))
        _, delta, digest = c2.publish_adversarial(path, adv, source, 2, provenance, write_json)
        self.assertEqual(delta, 2)
        self.assertEqual(digest, c2.file_sha256(path))
        self.assertEqual(c2.load_cached_adversarial(path, provenance).getpixel((0, 0)), (3, 52, 248))
        for field, value in (("pgd_config_sha256", "c" * 64), ("imprint_sha256", "d" * 64), ("eps_255", 4)):
            self.assertIsNone(c2.load_cached_adversarial(path, {**provenance, field: value}))
        source.save(path)
        self.assertIsNone(c2.load_cached_adversarial(path, provenance))
        path.with_suffix(".json").write_text("{", encoding="utf-8")
        self.assertIsNone(c2.load_cached_adversarial(path, provenance))

    def test_saved_rgb_budget_uses_exact_signed_uint8_differences(self):
        source = Image.new("RGB", (512, 512), (10, 15, 255))
        boundary = Image.new("RGB", source.size, (8, 17, 253))
        self.assertEqual(c2.verify_rgb_budget(source, boundary, 2), 2)
        oob = Image.new("RGB", source.size, (7, 15, 255))
        with self.assertRaisesRegex(c2.C2SampleError, "3/255 exceeds 2/255"):
            c2.publish_adversarial(self.root / "bad.png", oob, source, 2, {}, write_json)
        self.assertFalse((self.root / "bad.png").exists())
        self.assertFalse((self.root / "bad.json").exists())
        with self.assertRaisesRegex(c2.C2SampleError, "RGB images"):
            c2.verify_rgb_budget(source, Image.new("RGB", (4, 4)), 2)

    def test_missing_t94_is_explicit_error_and_in_unconditional_denominator(self):
        identity = {"block_id": 0, "pos": 0}
        for invalid in ({}, {"t94": "Unknown"}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(c2.C2SampleError, "t94"):
                c2.verifier_t94({"verdicts_primary": invalid})
        verifier = Mock(return_value={"verdicts_primary": {}})
        row = c2.pc_row(identity, {"ham_bits": 0}, 5, 0.2, verifier)
        verifier.assert_called_once_with()
        self.assertEqual(row["error"]["stage"], "base_verifier")
        self.assertIsNone(row["pre_pc_v94"])
        summary = c2.pc_accounting([row])
        self.assertEqual((summary["n"], summary["n_invalid"]), (1, 1))
        self.assertEqual(summary["pre_pc_94"]["Unwatermarked"], 0)

    def make_row(self, bid, pos, verdict, ham, cos=None):
        drift = {"ham_bits": ham}
        if cos is not None:
            drift["cos_drift"] = cos
        return c2.pc_row({"block_id": bid, "pos": pos}, drift, 5, 0.2, Mock(return_value={
            "verdicts_primary": {"t94": verdict}, "sign_detected": True, "ecc_decoded": True, "index_hat": pos,
            "gs_raw_match": 5000, "veto_triggered": False,
        }))

    def test_genuine_acceptance_uses_verifier_then_pc_and_keeps_all_attempts(self):
        rows = [
            self.make_row(0, 0, "Watermarked", 5, 0.1),
            self.make_row(0, 1, "Watermarked", 0, 0.3),
            self.make_row(0, 2, "Unverified", 7, 0.1),
            self.make_row(0, 3, "Forged", 0, 0.1),
        ]
        totals = c2.pc_accounting(rows)
        self.assertEqual(totals["pre_pc_accept_rate"], 0.5)
        self.assertEqual(totals["post_pc_accept_rate"], 0.25)
        self.assertEqual(totals["post_pc_94"], {"Watermarked": 1, "Forged": 2, "Unverified": 1, "Unwatermarked": 0})
        self.assertEqual((totals["alerts_ham"], totals["alerts_cos"], totals["alerts_deployed_or_rule"]), (1, 1, 2))

    def test_matched_20_and_full_50_output(self):
        full = [self.make_row(b, p, "Watermarked", 0 if p < 4 else 6)
                for b in range(5) for p in range(10)]
        expected_positions = [(b, p) for b in range(5) for p in range(4)]
        only_common = [r for r in full if (r["block_id"], r["pos"]) in expected_positions]
        totals = c2.cohort_accounting(full)
        self.assertEqual(totals["n"], 50)
        self.assertEqual(totals["post_pc_accept_rate"], 0.4)
        self.assertEqual(totals["matched_coco20"]["n"], 20)
        self.assertEqual(totals["matched_coco20"]["post_pc_accept_rate"], 1.0)
        dct = c2.cohort_accounting(only_common)
        self.assertEqual(dct["post_pc_94"], dct["matched_coco20"]["post_pc_94"])
        with self.assertRaisesRegex(ValueError, "Matched COCO cohort"):
            c2.cohort_accounting(only_common[1:])

    def test_released_entry_point_runs_genuine_verifier_and_reuses_bound_cache(self):
        arm = gate.DCT
        spec = {"hash_mode": "sscd", "msg_bits": 128, "is_dct": True, "veto_before_ecc": True}
        cal_path = self.root / "cal50_frozen_thresholds.json"
        manifest_path, protocol_path = self.root / "manifest.json", self.root / "protocol.json"
        aux_path = self.root / "tripwire_aux_fit/tripwire_appD_aux_fit.json"
        protocol, splits = sources_and_splits()
        manifest = {"splits": splits, "aux_pc_100": [{"prompt": f"mock calibration {n}"} for n in range(100)]}
        write_json(cal_path, {})
        write_json(manifest_path, manifest)
        write_json(protocol_path, protocol)
        write_json(aux_path, {"p_j": [0.1] * 128})

        def key_path(name):
            return self.root / f"{name}.pkl"

        for b in range(5):
            write_bytes(key_path(f"confirm_block_{b}"), str(b).encode())
        frozen = {
            "cal_sha256": c2.file_sha256(cal_path), "manifest_sha256": c2.file_sha256(manifest_path),
            "arm_config_sha256": c2.config_sha256(spec),
            "key_sha256": {str(b): c2.file_sha256(key_path(f"confirm_block_{b}")) for b in range(5)},
        }
        rgb = Image.new("RGB", (512, 512))
        png = io.BytesIO()
        rgb.save(png, format="PNG")
        fixture, _ = self.cross_fixture(png=png.getvalue(), frozen=frozen)
        confirm = self.root / "confirm100"
        for b in range(5):
            confirm.mkdir(exist_ok=True)
            (self.root / f"block_{b}").rename(confirm / f"block_{b}")
        write_json(confirm / "expected_imprint_cohort.json", fixture[4])

        artifacts = self.root / "assets"
        for rel in ("c1.py", "core.py", "sscd.pt", "sembind/dinov2-giant/model.safetensors",
                    "sembind/dinov2-giant/config.json", "sembind/dinov2-giant/preprocessor_config.json",
                    "sembind/sembind_masker.pth", "sembind/model.py"):
            write_bytes(artifacts / rel, rel.encode())
        features = np.eye(1, 128)
        ms = SimpleNamespace(
            generate_native=Mock(return_value=[rgb] * 100),
            encode_sscd=lambda images: np.repeat(features, len(images), axis=0),
            encode_dinov2_128=lambda images: np.zeros((len(images), 128), dtype=np.uint8),
            invert_plain_ddim=lambda images, bs: np.zeros((len(images), 4, 64, 64), dtype=np.float32),
        )
        verify = Mock(return_value={
            "verdicts_primary": {"t94": "Watermarked"}, "sign_detected": True, "ecc_decoded": True,
            "index_hat": 0, "gs_raw_match": 5000, "veto_triggered": False,
        })
        core = SimpleNamespace(__file__=str(artifacts / "core.py"), verify_sample_blind=verify,
                               binarize_sscd=lambda emb, q: (emb @ q >= 0).astype(np.uint8))
        c1 = SimpleNamespace(
            __file__=str(artifacts / "c1.py"), GATEC_ROOT=self.root, OUT_C1=self.root,
            MANIFEST_PATH=manifest_path, PROTO_PATH=protocol_path, CORE_ARMS={arm: spec},
            SSCD_PATH=artifacts / "sscd.pt", SEMBIND_DIR=artifacts / "sembind",
            SEMBIND_CODE_DIR=artifacts / "sembind", key_file_path=key_path, atomic_write_json=write_json,
            load_frozen_manifest_and_projs=lambda: (manifest, protocol, np.eye(128)[:, :64], np.eye(128)),
            validate_frozen_cal50=lambda path: {}, extract_frozen_thresholds=lambda *args: ({"t94": 0.1}, {}, {}),
            load_existing_key=lambda name: name, ModelSuite=lambda **opts: ms, make_channel_c1=lambda name: object(),
            apply_distortion=lambda image, *args, **opts: image,
        )
        with patch.dict(sys.modules, gateC_core=core, stageC1_confirm100_runner=c1), \
                patch.object(c2, "inspect_purifier_metadata", return_value={"mock": True}), \
                patch.object(c2, "purify_batch_pc", side_effect=lambda _, images, **opts: images), \
                patch.object(c2, "run_pgd_sscd_whitebox", side_effect=lambda _, source, *args: source) as pgd, \
                patch.object(np, "load", side_effect=AssertionError("released path opened private features")):
            c2.run_stage_c2([arm], [2])
            c2.run_stage_c2([arm], [2])
        self.assertEqual(pgd.call_count, 20)
        self.assertEqual(verify.call_count, 2 * 4 * 20)
        ms.generate_native.assert_called_once()
        obj = read_json(self.root / f"stageC2_pgd_pc/pgd_pc_{arm}_released.json")
        self.assertEqual(obj["status"], "COMPLETE")
        self.assertEqual(set(obj["genuine_pc_audit"]), set(c2.PC_CONDITIONS))
        self.assertEqual(obj["genuine_pc_audit"]["clean"]["post_pc_accept_rate"], 1.0)
        self.assertEqual(obj["eps"]["2"]["rows"][0]["target_hamming_after"], 0)
        self.assertEqual(obj["eps"]["2"]["matched_coco20"]["n"], 20)
