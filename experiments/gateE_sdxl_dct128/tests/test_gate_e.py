"""Offline SDXL geometry, calibration, custody and workflow tests."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from experiments.gateE_sdxl_dct128 import assets, carrier, cohorts, panel, protocol, run
from experiments.gateE_sdxl_dct128.checkpoints import Checkpoints, publish_json
from experiments.gateE_sdxl_dct128.runtime import SIZE, distort
from tools.repo_policy.policy import COMPUTE_POLICY


def result(arm, index=99, score=.5, flagged=False, z1=10.):
    drift = {"ham_bits": 45 if flagged else 5}
    if arm == protocol.DCT:
        drift["cos_drift"] = .1
    return {"raw_matches": 17000 if index is not None else 16000, "index_hat": index,
            "score": score if arm != protocol.BARE and index is not None else None,
            "drift": drift if arm != protocol.BARE and index is not None else None,
            "Z1_all": z1 if arm != protocol.BARE and index is not None else None,
            "Z1_shell": z1 if arm == protocol.DCT and index is not None else None}


class GeometryTests(unittest.TestCase):
    def test_exact_sdxl_geometry(self):
        self.assertEqual(protocol.PREREGISTRATION["layout"], {
            "shape": [4, 128, 128], "gspp_half": 32768, "raw_match_min": 16815,
            "dct_slots": 8192, "dct_radius_min": 48, "dct_tail_frac": .35})
        self.assertEqual(carrier.SDXLBlindGSPP.GS_REPS, 128)
        self.assertEqual(carrier.SDXLBlindGSPP.GS_RAW_THRESH, 16815)
        with self.assertRaisesRegex(ValueError, "finite"):
            carrier.latent(np.zeros((4, 64, 64)))

    def test_payload_roundtrip_both_channels(self):
        key = type("Key", (), {"k_prng": b"a" * 32})()
        rng = np.random.default_rng(15421)
        signs = rng.choice((-1, 1), size=carrier.DIM)
        payload = rng.integers(0, 2, size=128, dtype=np.uint8)
        for arm in (protocol.APPD, protocol.DCT):
            with self.subTest(arm=arm):
                z = carrier.embed(arm, signs, key, 22, payload)
                observed = carrier.coefficients(z, arm)
                np.testing.assert_array_equal(np.sign(observed), signs)
                np.testing.assert_array_equal(carrier.recover(arm, observed, 22, signs, key.k_prng), payload)
        slots, magnitude, flipped, _ = carrier.slot_parameters(protocol.DCT, 22, key.k_prng)
        self.assertEqual(len(slots), 8192)
        self.assertTrue(carrier.SHELL[slots].all())
        self.assertTrue((np.abs(magnitude[slots] - flipped) >= carrier.TAIL).all())

    @unittest.skipUnless(carrier.core.HAS_PRC_DEPS, "offline galois/ldpc unavailable")
    def test_scaled_prc_sign_layer(self):
        key = carrier.make_key("test-only", bytes(32))
        signs, _, _ = key.encode_signs(193, np.random.default_rng(99))
        draft = carrier.draft(protocol.BARE, signs, key, 193)
        candidate, _ = carrier.candidate(protocol.BARE, draft, key)
        self.assertEqual(candidate["index_hat"], 193)
        self.assertEqual(candidate["raw_matches"], 32768)

    def test_locked_distortions_preserve_geometry(self):
        source = Image.new("RGB", SIZE, "white")
        for condition in protocol.DISTORTIONS:
            with self.subTest(condition=condition):
                out = distort(source, condition, 19)
                self.assertEqual(out.size, SIZE)
                self.assertEqual(out.mode, "RGB")
        self.assertEqual(np.count_nonzero(np.asarray(distort(source, "erasing25", 19))[:, :, 0] == 0), 513**2)

    def test_shell_scrub_preserves_low_frequency_and_uses_only_untouched_shell_for_veto(self):
        key = type("Key", (), {"k_prng": b"a" * 32})()
        signs = np.random.default_rng(0).choice((-1, 1), size=carrier.DIM)
        z = carrier.embed(protocol.DCT, signs, key, 22, np.zeros(128, dtype=np.uint8))
        obs = carrier.coefficients(z, protocol.DCT)
        scrub = carrier.coefficients(carrier.scrub_magnitude(protocol.DCT, z, 303, shell_only=True), protocol.DCT)
        np.testing.assert_allclose(scrub[~carrier.SHELL], obs[~carrier.SHELL], atol=2e-7)
        np.testing.assert_array_equal(np.sign(scrub), np.sign(obs))
        slots, magnitude, flipped, _ = carrier.slot_parameters(protocol.DCT, 22, key.k_prng)

        def z1(coeffs):
            return carrier.reference_statistics(protocol.DCT, coeffs, signs, 22, key.k_prng,
                                                slots, magnitude, flipped)

        changed = obs.copy()
        changed[slots] = -100
        changed[~carrier.SHELL] = 100
        self.assertEqual(z1(obs)["Z1_shell"], z1(changed)["Z1_shell"])
        self.assertGreater(z1(obs)["Z1_shell"], 5)
        self.assertLess(z1(scrub)["Z1_shell"], 5)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.clean = {arm: [result(arm, score=j / 100) for j in range(24)] for arm in protocol.ARMS}
        self.aux = {arm: [result(arm)["drift"] for _ in range(100)] for arm in protocol.DRIFTS}
        self.weights = [.3] * 128

    def test_calibrate_matched92_with_optional_23_and_gate_pc(self):
        cal = protocol.freeze_calibration(self.clean, self.aux, self.weights, {"fixture": True})
        protocol.validate_calibration(cal, {"fixture": True})
        for arm in protocol.DRIFTS:
            self.assertEqual(cal["operating"][arm], {"threshold": .02, "accepted": 22})
            self.assertEqual(cal["operating_secondary"][arm], {"threshold": .01, "accepted": 23})
            self.assertFalse(protocol.decision(arm, result(arm, score=.01), cal)["accepted"])
            self.assertTrue(protocol.decision(arm, result(arm), cal)["accepted"])
            flagged = protocol.decision(arm, result(arm, flagged=True), cal)
            self.assertEqual((flagged["pre_pc_verdict"], flagged["verdict"]), ("Watermarked", "Forged"))
        self.assertEqual(cal["operating"][protocol.BARE]["threshold"], 16815)

    def test_missing_secondary_allows_primary_and_missing_primary_blocks(self):
        arm = protocol.DCT
        self.clean[arm][:2] = [result(arm, index=None)] * 2
        cal = protocol.freeze_calibration(self.clean, self.aux, self.weights, {})
        protocol.validate_calibration(cal, {})
        self.assertEqual(cal["operating"][arm]["accepted"], 22)
        self.assertIsNone(cal["operating_secondary"][arm])
        self.clean[arm][2] = result(arm, index=None)
        with self.assertRaisesRegex(ValueError, "matched92.*infeasible"):
            protocol.freeze_calibration(self.clean, self.aux, self.weights, {})
        with self.assertRaises(ValueError):
            protocol.validate_score(arm, result(arm, score=float("nan")))
        with self.assertRaises(ValueError):
            protocol.validate_score(arm, {**result(arm), "raw_matches": 16000})

    def test_ties_are_inclusive(self):
        for arm in protocol.DRIFTS:
            self.clean[arm][:] = [result(arm, score=.3)] * 24
        cal = protocol.freeze_calibration(self.clean, self.aux, self.weights, {})
        protocol.validate_calibration(cal, {})
        self.assertTrue(all(spec["accepted"] == 24 for spec in cal["operating"].values()))
        self.assertEqual(cal["operating_secondary"], {arm: cal["operating"][arm] for arm in protocol.DRIFTS})

    def test_pc_requires_all_100_synthetic_rows(self):
        self.aux[protocol.APPD][-1] = {"ham_bits": 105}
        cal = protocol.freeze_calibration(self.clean, self.aux, self.weights, {})
        self.assertAlmostEqual(cal["pc"][protocol.APPD]["ham_bits"], 6)
        self.aux[protocol.APPD].pop()
        with self.assertRaisesRegex(ValueError, "100 independent auxiliary PC rows"):
            protocol.freeze_calibration(self.clean, self.aux, self.weights, {})

    def test_four_verdicts_and_unconditional_reference_veto(self):
        cal = protocol.freeze_calibration(self.clean, self.aux, self.weights, {})
        arm = protocol.DCT
        for score in (None, .8):
            self.assertEqual(protocol.decision(arm, result(arm, score=score, z1=4.99), cal)["verdict"], "Forged")
        self.assertEqual(protocol.decision(arm, result(arm, score=None, z1=5.), cal)["verdict"], "Unverified")
        self.assertEqual(protocol.decision(arm, result(arm, z1=5.), cal)["verdict"], "Watermarked")
        self.assertEqual(protocol.decision(arm, result(arm, index=None), cal)["verdict"], "Unwatermarked")
        appd = protocol.APPD
        self.assertTrue(protocol.decision(appd, result(appd, score=None, z1=4.99), cal)["reference_veto"])


class CustodyTests(unittest.TestCase):
    def test_immutable_checkpoint_resume_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Checkpoints(Path(tmp), "run-a")
            expected = {"uid": 14, "arm": protocol.DCT}
            create = MagicMock(return_value={"case": "done"})
            self.assertEqual(store.record("b1/14/clean", expected, create, allow_compute=True), {"case": "done"})
            self.assertEqual(store.record("b1/14/clean", expected, create, allow_compute=False), {"case": "done"})
            create.assert_called_once()
            with self.assertRaisesRegex(ValueError, "foreign checkpoint"):
                store.load("b1/14/clean", {**expected, "uid": 15})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                store.record("b1/14/missing", expected, create, allow_compute=False)
            path = store.path("b1/14/clean")
            path.write_bytes(path.read_bytes().replace(b"done", b"wrong"))
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                store.load("b1/14/clean", expected)

    def test_duplicate_json_and_wrong_sha_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_bytes(b'{"x":1,"x":2}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                protocol.read(path)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                cohorts.pinned_read(path, "0" * 64, "test lock")
            with self.assertRaises(FileExistsError):
                publish_json(path, {"x": 3})
            self.assertEqual(path.read_bytes(), b'{"x":1,"x":2}')

    def test_wrong_asset_revision_rejected_before_file_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lock.json"
            sha = publish_json(path, {"model": protocol.MODEL_ID, "revision": "main", "variant": "fp16"})
            with self.assertRaisesRegex(ValueError, "pinned SDXL"):
                assets.check_assets(path, sha)

    def test_no_cuda_on_windows(self):
        with patch.object(assets.platform, "system", return_value="Windows"), \
             patch.object(assets.subprocess, "check_output") as query:
            with self.assertRaisesRegex(ValueError, "host 249"):
                assets.require_idle_gpu(COMPUTE_POLICY.hosts["249"], 7)
            query.assert_not_called()

    def test_cross_host_and_excluded_gpu_rejected_before_io(self):
        argv = ["run", "--queue", "queue.json", "--queue-sha", "unused", "--images", "val2017",
                "--asset-lock", "assets.json", "--asset-lock-sha", "unused", "--output", "unused", "--smoke"]
        with (patch.object(assets.subprocess, "check_output") as query,
              patch.object(assets, "output_path") as output,
              patch.object(run, "writer_lock") as lock,
              patch.object(run.sys, "stderr")):
            for host, gpu in (("196", 5), ("196", 7), ("249", 2), ("249", 3), ("249", 6)):
                with self.subTest(host=host, gpu=gpu):
                    self.assertEqual(run.main([*argv, "--host", host, "--gpu", str(gpu)]), 2)
            query.assert_not_called()
            output.assert_not_called()
            lock.assert_not_called()

    def test_each_authorized_gpu_is_queried_by_its_physical_slot(self):
        for host in COMPUTE_POLICY.hosts.values():
            slots = (0, 1, 2, 3) if host.host == "196" else (5, 7)
            for slot in slots:
                uuid = host.authorized_gpu_uuids[slot]
                with (self.subTest(host=host.host, gpu=slot),
                      patch.object(assets.platform, "system", return_value="Linux"),
                      patch.object(assets.Path, "is_dir", return_value=True),
                      patch.dict(assets.os.environ, {**COMPUTE_POLICY.offline_env, "HF_HOME": host.hf_home,
                                                       "CUDA_VISIBLE_DEVICES": uuid}, clear=True),
                      patch.object(assets.shutil, "disk_usage") as disk,
                      patch.object(assets.subprocess, "check_output", side_effect=[f"{uuid}, GPU, 24576, 0, 0", ""]) as query):
                    disk.return_value.free = assets.ASSUMED_DISK_BYTES
                    result = assets.require_idle_gpu(host, slot)
                    self.assertEqual((result["host"], result["slot"], result["uuid"]), (host.host, slot, uuid))
                    self.assertEqual([c.args[0][1:3] for c in query.call_args_list], [["-i", str(slot)]] * 2)

    def test_source_fingerprint_includes_pinned_adapters(self):
        files = run.code_fingerprint()
        self.assertIn("experiments/gateC_confirm_20261203/gateC_core.py", files)
        self.assertIn("scripts/defense/run_published_imprint_full.py", files)
        for digest in files.values():
            protocol.require_sha(digest, "source")


class PairedAuditTests(unittest.TestCase):
    def test_strict_block_pairing(self):
        keys = {f"block_{block}": sha256(bytes([block])).hexdigest() for block in range(4)}
        blocks, expected = [], []
        for block in range(4):
            expected.append({"block": block, "pairs": []})
            blocks.append([])
            for pos in range(8):
                uid = block * 8 + pos
                identity = {"uid": uid, "cover_uid": 500 + uid, "reprompt_uid": 600 + uid}
                expected[-1]["pairs"].append(identity)
                outcomes = {arm: {c: {"pre_pc_accept": True, "pc_flag": arm == protocol.DCT,
                                     "accepted": arm != protocol.DCT, "decoded_assigned_index": True,
                                     "verdict": "Forged" if arm == protocol.DCT else "Watermarked",
                                     "pre_pc_verdict": "Watermarked", "reference_veto": False}
                                  for c in protocol.CONDITIONS} for arm in protocol.ARMS}
                blocks[-1].append({**identity, "key_sha256": keys[f"block_{block}"], "outcomes": outcomes})
        result = panel.summarize_confirmation(blocks, expected, keys)
        paired = result["clean"]["paired"][f"{protocol.BARE}_minus_{protocol.DCT}"]
        self.assertEqual(paired["by_block"], [1.] * 4)
        self.assertEqual(paired["exact_block_sign_p"], .125)
        self.assertEqual(paired["exact_mcnemar_p"], 2 / 2**32)
        self.assertEqual(result["clean"]["rates"][protocol.DCT]["benign_ffr"], {"forged": 32, "n": 32, "rate": 1.})
        broken = deepcopy(blocks)
        broken[0][0]["cover_uid"] = 888
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            panel.summarize_confirmation(broken, expected, keys)
        broken = deepcopy(blocks)
        del broken[1][0]["outcomes"][protocol.BARE]["cross_imprint_151"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            panel.summarize_confirmation(broken, expected, keys)

    def test_null_union_counts_photographs(self):
        expected = [{"uid": i} for i in range(200)]
        rows = [{"uid": i, "trials": {f"block_{b}": {arm: {"accepted": i < b,
                "verdict": "Watermarked" if i < b else "Unwatermarked"} for arm in protocol.ARMS}
                                     for b in range(4)}} for i in range(200)]
        bare = panel.summarize_null(rows, expected)[protocol.BARE]
        self.assertEqual(bare["any_key"]["false_positives"], 3)
        self.assertEqual(bare["any_key"]["n_images"], 200)
        self.assertAlmostEqual(bare["per_key"]["block_0"]["one_sided_cp95_upper"], 1 - .05**(1 / 200))
        with self.assertRaisesRegex(ValueError, "custody"):
            panel.summarize_null(rows[:-1], expected)


class WorkflowTests(unittest.TestCase):
    def test_pipeline_barrier_requires_both_complete_shard_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp))
            expected = [{"null200": 100}] * 2
            processes = [MagicMock(pid=101, exitcode=0), MagicMock(pid=102, exitcode=0)]
            for slot in (0, 1):
                publish_json(args.output / f"null-gpu{slot}.json",
                             {"status": "SHARD_COMPLETE", "stage": "null", "pid": 101 + slot,
                              "counts": {"null200": 100 if slot == 0 else 99}, "run_sha256": "run",
                              "gpu": {"slot": slot}})
            with patch.object(run.multiprocessing, "get_context") as context, patch("builtins.print"):
                context.return_value.Process.side_effect = processes
                with self.assertRaisesRegex(ValueError, "Incomplete or foreign null shard on GPU 1"):
                    run.run_pipeline_stage(args, {}, (), {}, "run", {}, "null", expected)
            for process in processes:
                process.start.assert_called_once()
                process.join.assert_called_once()

    def test_freeze_uses_disjoint_coco_inputs_and_is_deterministic(self):
        captions = {"annotations": [{"id": i + 40, "image_id": i, "caption": f"captions for sample{i}"}
                                    for i in range(1, 20)]}
        train = {"annotations": [{"caption": "CAPTIONS for   sample8"}]}
        files = {i: f"{i:012d}.jpg" for i in range(1, 20)}
        pinned = ({"val": captions, "train": train, "gate_c": {}, "protocol": {}},
                  {"gate_d": protocol.GATE_D_SHA}, {2, 3},
                  {"captions for sample4"}, {sha256(files[5].encode()).hexdigest()}, set())
        splits = {"cal24": 2, "aux_pc_100": 2, "aux_appd_64": 2, "confirm32": 2, "cross_covers32": 2,
                  "reprompt32": 2, "null200": 2}

        def fake_photo(path):
            digest = sha256(path.name.encode()).hexdigest()
            return digest, int(digest[:16], 16)

        with patch.object(cohorts, "exclusion_inputs", return_value=pinned), \
             patch.object(cohorts, "inventory", return_value=files), \
             patch.object(cohorts, "photo", side_effect=fake_photo), \
             patch.object(cohorts, "validate"), patch.object(cohorts, "SPLITS", splits):
            first = cohorts.freeze(None, None, Path("fixture"), None, None)
            second = cohorts.freeze(None, None, Path("fixture"), None, None)
        self.assertEqual(first, second)
        ids = [r["uid"] for rows in first["cohorts"].values() for r in rows]
        self.assertEqual(len(set(ids)), 14)
        self.assertFalse(set(ids) & {2, 3, 4, 5, 8})

    def test_smoke_matrix_and_resume_without_runtime(self):
        image = Image.new("RGB", SIZE, "gray")
        runtime = MagicMock()
        runtime.metrics = []
        runtime.generate.return_value = image
        runtime.invert.return_value = np.zeros(carrier.SHAPE)
        runtime.imprint.return_value = {protocol.SMOKE_UPDATES: image}
        runtime.feature.side_effect = lambda arm, img: np.ones(128 if arm == protocol.APPD else 512, dtype=np.uint8)
        rng_key = MagicMock()
        rng_key.encode_signs.return_value = (np.ones(carrier.DIM), None, None)
        rng_key.decode_blind.return_value = {"gs_raw_match": 0, "index_hat": None, "detected": False}
        rng_key.k_prng = b"x" * 32
        rows = [{"uid": i, "prompt": f"test photo {i}", "seed": 100 + i, "sibling_seed": 200 + i}
                for i in range(4)]
        queue = {"cohorts": {"smoke2": rows[:2], "smoke_covers2": rows[2:]}}
        keys = {"smoke2": "1" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            store = Checkpoints(Path(tmp), "run")
            worker = panel.Panel(queue, None, store, keys, runtime=runtime, keys={"smoke2": rng_key},
                                 projection=np.ones((512, 128)))
            with patch.object(worker, "rgb", return_value=image):
                observed = worker.smoke()
            self.assertEqual(runtime.generate.call_count, 22)
            self.assertEqual(runtime.invert.call_count, 30)
            self.assertEqual(runtime.imprint.call_count, 12)
            self.assertEqual(set(observed[0]["outcomes"]), set(protocol.ARMS))
            auditor = panel.Panel(queue, None, store, keys)
            self.assertEqual(auditor.smoke(), observed)
            store.path(f"smoke2/0/{protocol.DCT}/cross_imprint").unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                auditor.smoke()


if __name__ == "__main__":
    unittest.main()
