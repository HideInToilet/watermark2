"""CPU-only coverage for P0 protocol, verifier math, matching and run custody."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from experiments.gateC_confirm_20261203 import gateC_core as core
from experiments.p0_closure_20261210 import assets, bundle, calibration, carrier, ledger, protocol, run, track_a, track_b
from experiments.p0_closure_20261210.runtime import geometry, psnr


def manifest_fixture():
    source = {"sources": [dict(uid=i, unified_source_index=(i if i < 100 else i + 150),
                               dataset=("COCO" if i < 100 else "SDP"), prompt=f"picture {i}") for i in range(200)]}
    blocks = [{"block_id": n, "indices": [*range(50 + n * 10, 60 + n * 10),
                                         *range(150 + n * 10, 160 + n * 10)]} for n in range(5)]
    return {"splits": {"dev50_indices": list(range(25)) + list(range(100, 125)),
                       "cal50_indices": list(range(25, 50)) + list(range(125, 150)),
                       "confirm100_blocks": blocks,
                       "confirm100_indices": [i for b in blocks for i in b["indices"]]}}, source


def scored(**kwargs):
    return {"sign": True, "ecc": True, "score": .4, "T_orig": 0., "pc_alert": False,
            "Z1_all": {"z": 8.}, "Z1_shell": {"z": 9.}, **kwargs}


class ProtocolTests(unittest.TestCase):
    def test_frozen_confirmation_key_pins_match_both_gate_c_audits(self):
        gate_c = assets.ROOT / "experiments/gateC_confirm_20261203"
        self.assertEqual(len(protocol.FROZEN_KEYS), 5)
        expected = {}
        for block, pin in enumerate(protocol.FROZEN_KEYS):
            with self.subTest(block=block):
                self.assertRegex(pin, r"\A[0-9a-f]{64}\Z")
            expected[f"confirm_block_{block}"] = pin
        null_audit = assets.read(gate_c / "stageC3_results/null2000_rgb_audit.json")
        full_audit = assets.read(gate_c / "stageC_results/gateC_full_summary.json")
        self.assertEqual(expected, null_audit["saved_confirmation_key_sha256"])
        self.assertEqual(expected, full_audit["stage_c3"]["saved_confirmation_key_sha256"])

    def test_balanced_disjoint_frozen_subsets(self):
        queue = protocol.cohorts(*manifest_fixture())
        for name, count in (("a1", 25), ("a2", 16), ("b", 20), ("cal", 25)):
            self.assertEqual(Counter(c.dataset for c in queue[name]), {"COCO": count, "SDP": count})
        self.assertLessEqual(set(queue["a2"]), set(queue["b"]))
        self.assertEqual({c.upstream_index - c.index for c in queue["a1"] if c.dataset == "SDP"}, {150})
        self.assertLessEqual(set(queue["b"]), set(queue["a1"]))
        self.assertFalse(set(c.uid for c in queue["cal"]) & set(c.uid for c in queue["a1"]))

    def test_rejects_misordered_and_overlapping_sources(self):
        manifest, source = manifest_fixture()
        manifest["splits"]["confirm100_blocks"][0]["indices"].reverse()
        with self.assertRaisesRegex(ValueError, "position strata"):
            protocol.cohorts(manifest, source)
        manifest, source = manifest_fixture()
        manifest["splits"]["cal50_indices"][0] = 50
        with self.assertRaisesRegex(ValueError, "overlaps"):
            protocol.cohorts(manifest, source)
        manifest, source = manifest_fixture()
        source["sources"][150]["uid"] = 300
        with self.assertRaisesRegex(ValueError, "identity at position 150"):
            protocol.cohorts(manifest, source)

    def test_two_threshold_verdicts_boundaries(self):
        inputs = (
            (scored(score=.4), "Watermarked"),
            (scored(score=.3), "Unverified"),
            (scored(score=.29), "Forged"),
            (scored(sign=False), "Unwatermarked"),
            (scored(ecc=False, Z1_shell={"z": 4.99}), "Forged"),
            (scored(ecc=False, Z1_shell={"z": 5.}), "Unverified"),
            (scored(Z1_shell={"z": None}), "Unverified"),
        )
        for row, expected in inputs:
            self.assertEqual(protocol.verdict(row, .4, "Z1_shell", lower=.3), expected)
        self.assertEqual(protocol.verdict(scored(ecc=False), .4, "Z1_all", appd=True), "Forged")
        self.assertEqual(protocol.verdict(scored(T_orig=2., ecc=False), .4, "Z1_all", appd=True), "Unverified")

    def test_pc_alert_and_unmeasured_counts(self):
        rows = [protocol.with_pc(scored(pc_alert=v), .4, "Z1_shell") for v in (True, False, None)]
        summary = protocol.outcome_counts(rows)
        self.assertEqual(summary["before"]["Watermarked"], 3)
        self.assertEqual(summary["after"]["Forged"], 1)
        self.assertEqual((summary["pc_evaluated"], summary["pc_alerts"]), (2, 1))

    def test_full_and_smoke_design(self):
        queue = protocol.cohorts(*manifest_fixture())
        smoke = protocol.smoke_queue(queue)
        self.assertEqual(len(track_a.jobs(queue, False)), 1878)
        self.assertEqual(len(track_a.jobs(smoke, True)), 32)
        self.assertEqual(len(track_b.jobs(queue, False)), 170)
        self.assertEqual(len(track_b.jobs(smoke, True)), 8)
        self.assertEqual(len(protocol.B2_GRID), 12)
        self.assertFalse(protocol.PROTOCOL["channel_feature_interaction_identified"])
        self.assertNotIn(protocol.PROTOCOL["missing_crossed_cell"], protocol.B1_ARMS)

    def test_generation_lock_separates_frozen_splits_and_reports_overlap(self):
        manifest, source = manifest_fixture()
        manifest["aux_pc_100"] = [{"aux_idx": i, "image_id": str(i), "prompt": f"random topic {i}"}
                                  for i in range(100)]
        manifest["aux_pc_100"][0]["prompt"] = source["sources"][50]["prompt"]
        queue = protocol.cohorts(manifest, source)
        full, lock = protocol.generation_lock(manifest, queue, False)
        smoke, small_lock = protocol.generation_lock(manifest, protocol.smoke_queue(queue), True)
        self.assertEqual((len(full), len(smoke), lock["aux_pc_prompt_overlap"]), (100, 4, 1))
        self.assertEqual(len(small_lock["generation"]["A_cal"]), 4)
        self.assertNotEqual(full[0]["generation_seed"], smoke[0]["generation_seed"])
        self.assertEqual(protocol.seed_for("full", "A", "signs", 50),
                         lock["generation"]["A_confirm"][0]["generation_seed"])
        self.assertEqual(set(lock["aux_pc"][0]), {"aux_idx", "image_id", "generation_seed"})

    def test_clean_thresholds_use_only_eligible_scores_and_no_historical_fallback(self):
        point = calibration.fit_point([None, .28, .45, None])
        self.assertEqual(point["chosen_threshold"], .28)
        self.assertEqual(point["point"], "maximum_eligible_recall")
        rejected = calibration.fit_point([None, None])
        self.assertIsNone(rejected["chosen_threshold"])
        self.assertEqual(protocol.verdict(scored(), None, "Z1_shell"), "Unverified")
        with self.assertRaisesRegex(ValueError, "No eligible"):
            calibration.require_operating_points({"test": rejected})

    def test_pc_quantiles_are_variant_specific_and_need_distinct_identities(self):
        dataset = [{"generation_seed": i, "purifier_seed": i + 100, "image_id": str(i),
                    "sscd_cos_drift": i / 100, "sscd_q128_ham": i, "secret_q128_ham": i + 2,
                    "dinov2_128_ham": i // 2} for i in range(100)]
        cutoffs = calibration.pc_thresholds(dataset)
        self.assertEqual(cutoffs["sscd_q128_ham_q99"], 99.)
        self.assertEqual(cutoffs["secret_q128_ham_q99"], 101.)
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            calibration.pc_thresholds(dataset + dataset[:1])

    def test_pareto_uses_actual_acceptance(self):
        rows = [{"after": "Forged", "lpips": .2, "psnr": 28},
                {"after": "Watermarked", "lpips": .2, "psnr": 28},
                {"after": "Forged", "lpips": .1, "psnr": 30}]
        self.assertEqual(protocol.pareto(rows), rows[1:])


class CarrierTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(72)

    def test_secret_projection_orthonormal_and_domain_keyed(self):
        q = carrier.projection(b"a" * 32)
        np.testing.assert_array_equal(q, carrier.projection(b"a" * 32))
        np.testing.assert_allclose(q.T @ q, np.eye(128), atol=1e-12)
        self.assertNotEqual(carrier.array_sha(q), carrier.array_sha(carrier.projection(b"b" * 32)))
        with self.assertRaises(ValueError):
            carrier.projection(b"short")

    def test_exact_spatial_and_full_dct_slot_energy_match(self):
        signs = self.rng.choice([-1., 1.], 16384)
        payload = self.rng.integers(0, 2, size=128, dtype=np.uint8)
        spatial = carrier.channel(protocol.SPATIAL)
        full = carrier.channel(protocol.FULL)
        a = spatial.embed(17, b"test".ljust(32, b"0"), signs, signs, payload)
        b = full.embed(17, b"test".ljust(32, b"0"), signs, signs, payload)
        carrier.matched_energy(a, b)
        self.assertNotAlmostEqual(a["ll_leak_l2_sq"], b["ll_leak_l2_sq"])
        self.assertEqual(a["slot_sig"], b["slot_sig"])
        with self.assertRaisesRegex(ValueError, "matched slots"):
            carrier.matched_energy(a, {**b, "energy_l2_sq": b["energy_l2_sq"] + .1})

    def test_same_shell_carrier_independent_of_feature(self):
        bits = self.rng.integers(0, 2, size=128, dtype=np.uint8)
        signs = self.rng.choice([-1., 1.], 16384)
        a = carrier.channel(protocol.SHELL_SSCD).embed(0, b"x" * 32, signs, signs, bits)
        b = carrier.channel(protocol.SHELL_DINO).embed(0, b"x" * 32, signs, signs, bits)
        np.testing.assert_array_equal(a["z_wm"], b["z_wm"])

    def test_scrub_shell_preserves_low_values_and_signs(self):
        z = self.rng.standard_normal((4, 64, 64))
        w = core.latent_to_dct(z)
        s, mask = carrier.scrub(z, 12, True)
        ws = core.latent_to_dct(s)
        np.testing.assert_allclose(ws[~mask], w[~mask], atol=2e-7)
        np.testing.assert_array_equal(ws < 0, w < 0)
        self.assertTrue(np.all(ws[mask] != w[mask]))
        full, all_coords = carrier.scrub(z, 12, False)
        self.assertTrue(all_coords.all())
        np.testing.assert_array_equal(core.latent_to_dct(full) < 0, w < 0)
        np.testing.assert_allclose(core.latent_to_dct(carrier.attenuate(z, .3))[mask], .3 * w[mask], atol=2e-7)

    def test_frozen_reference_split_and_unidentifiable_preserved_witness(self):
        signs = self.rng.choice([-1., 1.], 16384)
        key = SimpleNamespace(k_prng=b"r" * 32)
        channel = carrier.channel(protocol.DCT)
        bits = self.rng.integers(0, 2, size=128, dtype=np.uint8)
        e = channel.embed(7, key.k_prng, signs, signs, bits)
        ds = {"detected": True, "sigma_hat": signs, "index_hat": 7, "gs_raw_match": 8192, "gs_maj_match": 256}
        kwargs = {"arm": protocol.DCT, "feature": self.rng.standard_normal(512),
                  "q": carrier.projection(b"k" * 32), "weights": None, "decoded": ds}
        row = carrier.observe(e["z_wm"], key, channel, **kwargs)
        self.assertTrue(row["ecc"])
        self.assertGreater(row["Z1_all"]["z"], row["Z1_shell"]["z"])
        self.assertGreater(row["Z1_shell"]["z"], 5.)
        for shell_only in (True, False):
            changed, mask = carrier.scrub(e["z_wm"], 19, shell_only)
            row = carrier.observe(changed, key, channel, resampled=mask, **kwargs)
            self.assertIsNotNone(row["Z1_shell"]["z"])
            self.assertIsNone(row["preserved_Z1_shell"]["z"])
            self.assertEqual(row["preserved_Z1_shell"]["n_ref"], 0)
            self.assertEqual(row["preserved_Z1_all"]["z"] is not None, shell_only)

    def test_radial_decoder_preserves_sign_and_second_half(self):
        calls = []

        class Key:
            HALF = 8192
            max_bp_iter = 8
            k_prng = b"x" * 32

            def decode_blind(self, values, default_var):
                calls.append((self.max_bp_iter, default_var, values.copy()))
                return dict(detected=False, index_hat=None, gs_raw_match=4116, gs_maj_match=130)

        z = self.rng.standard_normal((4, 64, 64)).astype(np.float32)
        key = Key()
        result = carrier.decoder_comparison(z, key, None, 1, None)
        self.assertEqual([x[:2] for x in calls], [(8, 1.5), (20, 1.5)])
        self.assertEqual(key.max_bp_iter, 8)
        np.testing.assert_array_equal(calls[0][2][8192:], calls[1][2][8192:])
        np.testing.assert_array_equal(calls[0][2] < 0, calls[1][2] < 0)
        self.assertEqual(result["latent_sha256"], carrier.array_sha(z))


class ResumptionTests(unittest.TestCase):
    def test_reuse_seed_row_and_saved_latent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = ledger.entropy(root)
            config = {"commit": "a" * 40, "track": "A"}
            first = ledger.Ledger(root, config, ["r1", "r2"], max_blobs=1)
            seeds = first.seeds("query", 81)
            self.assertEqual(len(set(seeds)), 81)
            z = np.linspace(0, 1, 16384, dtype=np.float32).reshape(4, 64, 64)
            first.latent("latent", lambda: z)
            first.run("r1", lambda: {"value": .9})
            second = ledger.Ledger(root, config, ["r1", "r2"], max_blobs=1)
            excluded = Mock(side_effect=AssertionError("checkpoint should be reused"))
            self.assertEqual(second.run("r1", excluded), {"value": .9})
            self.assertEqual(second.seeds("query", 81), seeds)
            np.testing.assert_array_equal(second.latent("latent", excluded), z)
            self.assertEqual(ledger.entropy(root), secret)
            with self.assertRaisesRegex(ValueError, "configuration"):
                ledger.Ledger(root, {**config, "commit": "b" * 40}, ["r1", "r2"], max_blobs=1)
            with self.assertRaisesRegex(ValueError, "Incomplete queue"):
                second.complete({})
            second.run("r2", lambda: {"ok": True})
            second.complete({"observations": 2})
            self.assertTrue((root / "TRACK_A_DONE").is_file())

    def test_frozen_calibration_is_read_back_and_bound_to_run(self):
        with TemporaryDirectory() as tmp:
            state = ledger.Ledger(Path(tmp), {"track": "A"}, ["job"], max_blobs=0)
            point = {"path": "fresh", "threshold": .2}
            self.assertEqual(state.freeze("calibration", point), point)
            self.assertEqual(state.freeze("calibration"), point)
            with self.assertRaisesRegex(ValueError, "state changed"):
                state.freeze("calibration", {**point, "threshold": .3})

    def test_nonfinite_and_tamper_fail_closed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = ledger.Ledger(root, {"track": "B"}, ["job"], max_blobs=0)
            with self.assertRaises(ValueError):
                state.run("job", lambda: {"value": float("nan")})
            self.assertFalse((root / "rows/job.json").exists())
            state.run("job", lambda: {"value": .9})
            path = root / "rows/job.json"
            row = ledger.read(path)
            row["payload"]["value"] = .1
            ledger.replace(path, row)
            with self.assertRaisesRegex(ValueError, "Untrusted checkpoint"):
                state.run("job", lambda: {"value": .9})

    def test_offline_and_uuid_contract(self):
        environment = assets.environment(assets.GPU["A"])
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], assets.GPU["A"])
        self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
        self.assertEqual(environment["TRANSFORMERS_OFFLINE"], "1")
        self.assertTrue(all(Path(environment[k]).is_relative_to(assets.RUN_ROOT) for k in assets.CACHE_VARS))
        with patch.object(assets, "require_host"), patch.object(assets.subprocess, "check_output") as cli:
            cli.side_effect = [f"{u}, 0, 1, 24576" if idx == 0 else "" for u in assets.GPU.values() for idx in range(2)]
            receipt = assets.gpu_receipt(idle=True)
        self.assertEqual([row["compute_pids"] for row in receipt.values()], [[], []])
        self.assertTrue(all(any(arg == "--id=" + uuid for uuid in assets.GPU.values())
                            for [args], _ in (call for call in cli.call_args_list) for arg in args if arg.startswith("--id=")))

    def test_code_bundle_imports_in_isolation(self):
        manifest = {"commit": "d" * 40, "files": {}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in bundle.CODE:
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                content = (assets.ROOT / name).read_bytes()
                dest.write_bytes(content)
                manifest["files"][name] = sha256(content).hexdigest()
            (root / "source_manifest.json").write_bytes(protocol.canonical(manifest))
            environment = {**os.environ, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
            script = ('import json; from experiments.p0_closure_20261210.run import code_receipt; '
                      'print(json.dumps(code_receipt("dddddddddddddddddddddddddddddddddddddddd")))')
            observed = json.loads(subprocess.check_output([sys.executable, "-c", script], cwd=root,
                                                          env=environment, text=True))
        self.assertEqual(observed["file_count"], len(bundle.CODE))
        self.assertEqual(observed["manifest_sha256"], protocol.digest(manifest))

    def test_code_bundle_budget_bound(self):
        manifest, source = manifest_fixture()
        with patch.object(assets, "read", side_effect=[manifest, source]):
            self.assertLess(run.max_full_bytes(), assets.BUDGET_BYTES)


class MatchedReportTests(unittest.TestCase):
    def test_b1_reports_all_cells_and_conditions(self):
        row = {"arms": {arm: {"pass1_pass2": dict.fromkeys(track_b.FIDELITY, 0.),
                              "conditions": {"clean": {**protocol.with_pc(scored(), .5, "Z1_shell"),
                                                         "before_all": "Forged", "after_all": "Forged"}}}
                        for arm in protocol.B1_ARMS},
               "bare_dct_gspp": dict.fromkeys(("lpips", "sscd", "lpips_to_paired_shell_release",
                                               "sscd_to_paired_shell_release"), 0.)}
        second = deepcopy(row)
        second["arms"][protocol.FULL]["conditions"]["clean"]["after_all"] = "Watermarked"
        result = track_b.summarize_b1([row, second])
        self.assertEqual(set(result["arms"]), set(protocol.B1_ARMS))
        contrast = result["matched_acceptance_contrasts"]["dct_vs_spatial_given_sscd"]["clean_after"]
        self.assertEqual(contrast, {"n_pairs": 2, "delta_acceptance": .5, "left_only": 1, "right_only": 0})
        self.assertFalse(result["channel_feature_interaction_identified"])

    def test_calibration_on_fidelity_and_ordered_severities(self):
        m = {"blur": {"mild": {"psnr": 29., "lpips": .1}, "moderate": {"psnr": 23., "lpips": .2}},
             "attenuation": {"0.0": {"psnr": 23., "lpips": .2}, "0.5": {"psnr": 29., "lpips": .1},
                             "1.0": {"psnr": 120., "lpips": 0.}}}
        rows = [{"uid": i, "clean_scores": dict.fromkeys(protocol.B1_ARMS, .5),
                 "clean_scores_all": dict.fromkeys(protocol.B1_ARMS, .4), "grid_scores": {"r0_m1024": .6},
                 "b3_scores": {protocol.DCT: .5, protocol.APPD: 2.},
                 "attenuation_fit": {protocol.DCT: m, protocol.APPD: m}} for i in range(50)]
        result = track_b.build_calibration(rows)
        self.assertEqual(result["n"], 50)
        self.assertEqual(result["attenuation"][protocol.APPD]["mild"]["factor"], .5)
        self.assertEqual(result["attenuation"][protocol.APPD]["moderate"]["factor"], 0.)
        self.assertEqual(result["arm_points"][protocol.SHELL_DINO]["n_eligible"], 50)
        self.assertEqual(result["arm_points_all"][protocol.FULL]["chosen_threshold"], .4)

    def test_geometry_and_finite_psnr(self):
        im = Image.new("RGB", (512, 512), "white")
        self.assertEqual(psnr(im, im), protocol.PROTOCOL["psnr_max_db"])
        self.assertEqual(geometry(im, "crop75").getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(geometry(im, "cropscale75").getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(geometry(im, "rotate15").size, (512, 512))


if __name__ == "__main__":
    unittest.main()
