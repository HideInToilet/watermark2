"""Offline coverage for the P1 entry point, strict sampling and checkpoints."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from experiments.gateC_confirm_20261203.quality_panel import build_manifest as manifest
from experiments.gateC_confirm_20261203.quality_panel import evaluate, p1_generation, p1_metrics, run_p1
from experiments.gateD_dct128_20261208 import manifest as gate_d


class TestP1(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def freeze(self, name, data):
        path = self.root / name
        manifest.write_json(path, data)
        return path

    def test_disjoint_panel_freezes_complete_reference_and_keeps_prefix(self):
        images = self.root / "images"
        images.mkdir()
        for i, tone in enumerate((10, 40, 80, 80, 160, 180, 200, 220), 1):
            Image.new("RGB", (8, 8), color=(tone, 0, 0)).save(images / f"{i:012d}.jpg")
        val = self.freeze("val.json", {
            "images": [{"id": i, "file_name": f"{i:012d}.jpg"} for i in range(1, 9)],
            "annotations": [{"id": i, "image_id": i, "caption": f"Prompt {i}"} for i in range(1, 9)]
            + [{"id": 15, "image_id": 5, "caption": "Disjoint alternate"}],
        })
        train = self.freeze("train.json", {"annotations": [{"caption": "Prompt 6"}]})
        gate = self.freeze("gate.json", {
            "aux_fit_500": [{"image_id": 1, "prompt": "  PROMPT 5 "}],
            "aux_thresh_1000": [], "aux_pc_100": [], "null_2000_disjoint": [],
        })
        protocol = self.freeze("protocol.json", {
            "sources": [], "reprompt_i2p_200": [], "cross_covers_200": [],
            "null_core_200": [{"source_id": "coco-test-40",
                               "file_sha256": manifest.file_sha256(images / "000000000003.jpg")}],
        })
        d_manifest = self.freeze("gate_d.json", {
            "inputs_sha256": {name: manifest.file_sha256(path) for name, path in (
                ("val", val), ("train", train), ("gate_c", gate), ("protocol", protocol))},
            "cohorts": {"confirm128": [{"uid": 2, "prompt": "Gate D", "sha256": "f" * 64}]},
        })
        with (patch.object(manifest, "GATE_D_MANIFEST_SHA256", manifest.file_sha256(d_manifest)),
              patch.object(manifest, "COCO_VAL_IMAGES", 8),
              patch.dict(gate_d.SPLITS, {"confirm128": 1}, clear=True),
              patch.dict(manifest.PANEL_SIZES, coco1k=2, coco4998=3)):
            def build(panel):
                return manifest.build_manifest(val, train, images, gate, protocol, panel=panel,
                                               seed=20261206, gate_d_manifest=d_manifest)
            small = build("coco1k")
            full = build("coco4998")
            self.assertEqual(small["coco"]["rows"], full["coco"]["rows"][:2])
            self.assertEqual(small["fid_reference"], full["fid_reference"])
            self.assertEqual({r["image_id"] for r in full["coco"]["rows"]}, {5, 7, 8})
            self.assertEqual({r["sample_id"] for r in full["fid_reference"]["rows"]},
                             {"coco:5", "coco:6", "coco:7", "coco:8"})
            self.assertEqual(next(r["caption_id"] for r in full["coco"]["rows"] if r["image_id"] == 5), 15)
            (images / "000000000001.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "1 missing"):
                build("coco1k")

    def test_release_checkpoint_reuses_and_refuses_tampering(self):
        row, = p1_generation.paired_rows([{"sample_id": "coco:3", "image_id": 3}])
        generate = Mock(return_value=Image.new("RGB", (512, 512)))
        arm = p1_generation.ARMS[0]
        output, reused = p1_generation.release_checkpoint(self.root, arm, row, "run", generate)
        self.assertFalse(reused)
        self.assertTrue(p1_generation.release_checkpoint(self.root, arm, row, "run", generate)[1])
        generate.assert_called_once()
        with self.assertRaisesRegex(ValueError, "identity"):
            p1_generation.release_checkpoint(self.root, arm, row, "other run", generate)
        output["path"].write_bytes(b"0" * output["bytes"])
        with self.assertRaisesRegex(ValueError, "digest changed"):
            p1_generation.release_checkpoint(self.root, arm, row, "run", generate)

    def test_seed_is_stable_for_selected_rows_and_drives_both_watermarked_reference_latents(self):
        rows = [{"sample_id": "coco:5", "image_id": 5}, {"sample_id": "coco:7", "image_id": 7}]
        pair = p1_generation.paired_rows(rows)
        self.assertEqual(pair[1], p1_generation.paired_rows(rows[1:])[0])
        key = Mock()
        key.encode_signs.side_effect = lambda index, rng: (rng.choice([-1, 1], 16384), index, None)
        core = Mock()
        core.keyed_mag_streams.return_value = (np.ones(16384),)
        outputs = p1_generation.reference_latents(core, key, pair[1])
        retry = p1_generation.reference_latents(core, key, pair[1])
        for a, b in zip(outputs, retry):
            np.testing.assert_equal(a, b)
        expects = np.random.default_rng(pair[1]["seed"]).standard_normal((4, 64, 64)).astype(np.float32)
        np.testing.assert_equal(outputs[0], expects)
        np.testing.assert_equal(outputs[3], outputs[1])
        self.assertEqual(outputs[2], 7)

    def test_feature_cache_is_bound_to_reference_bytes_and_refuses_corruption(self):
        inputs = [{"sample_id": "coco:3", "sha256": "1" * 64}]
        compute = Mock(return_value=np.ones((1, 2048), dtype=np.float32))
        args = self.root, "reference_fid", "0" * 64, {"version": "test"}, inputs, compute
        self.assertFalse(p1_metrics.cached_features(*args)[1]["cache_hit"])
        self.assertTrue(p1_metrics.cached_features(*args)[1]["cache_hit"])
        compute.assert_called_once()
        cache, = self.root.glob("*.npz")
        with np.load(cache, allow_pickle=False) as archive:
            data = dict(archive.items())
        data["features"][0, 0] = 2
        np.savez(cache, **data)
        with self.assertRaisesRegex(ValueError, "cache content"):
            p1_metrics.cached_features(*args)
        inputs[0]["sha256"] = "2" * 64
        self.assertFalse(p1_metrics.cached_features(*args)[1]["cache_hit"])

    def test_psnr_and_bootstrap_preserve_infinity_as_standard_json(self):
        black = Image.new("RGB", (512, 512))
        white = Image.new("RGB", (512, 512), color="white")
        self.assertEqual(p1_metrics.psnr(black, white), 0)
        self.assertEqual(p1_metrics.psnr(black, black), float("inf"))
        draws = np.array([[0, 0], [0, 1], [1, 1]], dtype=int)
        out = p1_metrics.paired_summary([0, float("inf")], draws, allow_infinite=True)
        self.assertEqual((out["mean"], out["median"], out["p10"], out["p90"], out["n_infinite"]),
                         ("Infinity", "Infinity", 0, "Infinity", 1))
        self.assertEqual(out["mean_ci95"], [0, "Infinity"])
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        with self.assertRaisesRegex(ValueError, "Invalid paired"):
            p1_metrics.paired_summary([0, float("nan")], draws, allow_infinite=True)

    def test_low_rank_fid_matches_known_translated_distribution(self):
        feature = np.eye(4, dtype=np.float32)[:3]
        offset = np.full(4, 2, dtype=np.float32)
        reference = evaluate.reference_fid_moments(feature)
        self.assertAlmostEqual(evaluate.fid_score(reference, feature + offset), 16.0, places=6)

    def test_four_arm_metric_wiring_and_reference_cache(self):
        rows = [{"sample_id": f"coco:{i}", "prompt": f"prompt {i}"} for i in range(2)]
        references = []
        for i, row in enumerate(rows):
            name = f"reference{i}.png"
            Image.new("RGB", (512, 512), (i, 0, 0)).save(self.root / name)
            references.append({"sample_id": row["sample_id"], "reference_file": name,
                               "reference_sha256": manifest.file_sha256(self.root / name)})
        releases = {}
        for j, arm in enumerate(p1_generation.ARMS):
            releases[arm] = []
            for i in range(2):
                path = self.root / f"release{j}_{i}.png"
                Image.new("RGB", (512, 512), (i + j, 0, 0)).save(path)
                releases[arm].append({"path": path, "sha256": manifest.file_sha256(path)})

        def colors(_model, images, _batch_size):
            return np.array([[im.getpixel((0, 0))[0], 1, 0, 0] for im in images], dtype=np.float32)

        fake = Mock()
        fake.fid.side_effect = colors
        fake.clip.return_value = Mock(), Mock(), Mock()
        fake.clip_features.side_effect = lambda _encode, _prep, ims, _bs: np.ones((len(ims), 4), np.float32)
        fake.lpips_distance.return_value = 0.125
        torch = Mock()
        torch.cuda.get_device_name.return_value = "fixture"
        torch.version.cuda = "fixture"
        identity = {"weights": {"fid": "0" * 64, "clip": "1" * 64}, "code": {"p1_metrics.py": "fixture"},
                    "runtime": dict.fromkeys(("torch", "torchvision", "Pillow", "pytorch-fid", "open_clip_torch"),
                                             "fixture")}
        configs = {name: {**cfg, "dimensions": 4} for name, cfg in evaluate.METRIC_CONFIG.items()}
        with (patch.object(run_p1, "MetricModels", return_value=fake),
              patch.object(run_p1, "measure", side_effect=lambda _torch, action: (action(), {})),
              patch.dict(evaluate.METRIC_CONFIG, configs)):
            args = (self.root / "features", self.root, {"fid_reference": {"rows": references}}, rows,
                    releases, {}, identity, torch)
            scores, _, caches = run_p1.extract_quality(*args)
            self.assertEqual(list(scores), list(p1_generation.ARMS))
            np.testing.assert_allclose([scores[arm]["fid"] for arm in p1_generation.ARMS], [0, 1, 4, 9],
                                       atol=1e-12)
            self.assertEqual(scores["bare_gspp"]["paired_against"]["bare_gspp"]["psnr_db"]["mean"], "Infinity")
            self.assertEqual(scores["bare_gspp"]["paired_against"]["unwatermarked_sd21"]["lpips"]["mean"], 0.125)
            self.assertFalse(caches["fid_reference"]["cache_hit"])
            self.assertTrue(run_p1.extract_quality(*args)[2]["fid_reference"]["cache_hit"])
            self.assertEqual(fake.fid.call_count, 5)

    def test_entry_refuses_non_offline_environment_and_smoke_gpu_5(self):
        argv = []
        for name in ("val-captions", "train-captions", "image-dir", "gate-d-manifest", "asset-lock", "output"):
            argv.extend([f"--{name}", "fixture"])
        with patch.dict(run_p1.os.environ, {"HF_HUB_OFFLINE": "0"}), patch.object(run_p1, "run") as execute:
            self.assertEqual(run_p1.main([*argv, "--smoke"]), 1)
            self.assertEqual(run_p1.main([*argv, "--smoke", "--gpu", "5"]), 1)
            execute.assert_not_called()
