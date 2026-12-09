"""Offline coverage for the P1 entry point, strict sampling and checkpoints."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch, sentinel

import numpy as np
from PIL import Image

from experiments.gateC_confirm_20261203.quality_panel import build_manifest as manifest
from experiments.gateC_confirm_20261203.quality_panel import evaluate, p1_generation, p1_metrics, run_p1
from experiments.gateD_dct128_20261208 import manifest as gate_d
from tools.repo_policy.policy import COMPUTE_POLICY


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
            "aux_thresh_1000": [], "aux_pc_100": [],
            "null_2000_disjoint": [{"image_id": i, "file_sha256": manifest.file_sha256(images / f"{i:012d}.jpg")}
                                   for i in (1, 7)],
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
              patch.object(manifest, "MIN_COCO1K_ELIGIBLE", 3),
              patch.dict(gate_d.SPLITS, {"confirm128": 1}, clear=True),
              patch.dict(manifest.PANEL_SIZES, coco1k=2, coco4998=3)):
            def build(panel):
                return manifest.build_manifest(val, train, images, gate, protocol, panel=panel,
                                               seed=20261206, gate_d_manifest=d_manifest)
            small = build("coco1k")
            full = build("coco4998")
            self.assertEqual(small["coco"]["rows"], full["coco"]["rows"][:2])
            self.assertEqual(small["fid_reference"], full["fid_reference"])
            self.assertEqual(small["coco"]["eligible_images"], 3)
            self.assertEqual({r["image_id"] for r in full["coco"]["rows"]}, {5, 7, 8})
            fid = full["fid_reference"]
            self.assertEqual(fid["n"], 8)
            self.assertEqual([r["sample_id"] for r in fid["rows"]], [f"coco:{i}" for i in range(1, 9)])
            self.assertEqual(fid["inventory_sha256"], manifest.config_sha256(fid["rows"]))
            groups = full["gate_c_overlap"]["groups"]
            self.assertEqual(groups["gate_c_null2000"]["matched_samples"], {"n": 1, "sample_ids": ["coco:7"]})
            self.assertEqual(groups["gate_c_null2000"]["reference_sha256"]["n"], 1)
            self.assertIn("gate_d_confirm128", groups)
            self.assertIn("train2017", groups)
            self.assertTrue(all(field["n"] == 0 for name, fields in groups.items() if name != "gate_c_null2000"
                                for field in fields.values()))
            self.assertEqual(next(r["caption_id"] for r in full["coco"]["rows"] if r["image_id"] == 5), 15)
            with patch.object(manifest, "MIN_COCO1K_ELIGIBLE", 4):
                with self.assertRaisesRegex(ValueError, "Need at least 4 eligible COCO images, found 3"):
                    build("coco1k")
            Image.new("RGB", (8, 8), color=(0, 10, 0)).save(images / "000000000001.jpg")
            changed = build("coco1k")
            self.assertEqual(changed["coco"]["rows"], small["coco"]["rows"])
            self.assertNotEqual(changed["fid_reference"]["inventory_sha256"], fid["inventory_sha256"])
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

    def test_clip_backend_controls_dimensions_and_cache_identity(self):
        inputs = [{"sample_id": "coco:3", "prompt_sha256": "1" * 64}]
        for backend, dims in (("transformers_vitl14", 768), ("openclip_vitg14", 1024)):
            compute = Mock(return_value=np.ones((1, dims), dtype=np.float32))
            args = self.root, "clip_text", "0" * 64, {}, inputs, compute
            self.assertFalse(p1_metrics.cached_features(*args, clip_backend=backend)[1]["cache_hit"])
            self.assertTrue(p1_metrics.cached_features(*args, clip_backend=backend)[1]["cache_hit"])
            compute.assert_called_once()
        backends = set()
        for path in self.root.glob("*.npz"):
            with np.load(path, allow_pickle=False) as cache:
                backends.add(cache["clip_backend"].item())
        self.assertEqual(backends, set(p1_metrics.CLIP_BACKENDS))

    def test_fid_rejects_missing_and_modified_weights_without_importing(self):
        path = self.root / "fid.pth"
        models = p1_metrics.MetricModels({"fid": path, "pytorch_fid_lib": self.root}, Mock(),
                                        p1_metrics.DEFAULT_CLIP_BACKEND)
        with patch.object(p1_metrics, "import_fid_inception") as import_fid:
            with self.assertRaisesRegex(ValueError, "Missing FID weights"):
                models.inception()
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "FID weights SHA-256 mismatch"):
                models.inception()
            import_fid.assert_not_called()

    def test_fid_asset_lock_requires_the_entire_published_digest(self):
        roles = ("fid", "clip", "alexnet", "lpips_linear", "sd21", "sscd", "projections", "dino", "masker", "sembind_source")
        lock = {"clip_backend": "transformers_vitl14", "paths": {"alexnet": self.root, "lpips_linear": self.root},
                "sha256": dict.fromkeys(roles, "0" * 64)}
        lock["sha256"]["fid"] = "6726825d" + "0" * 56
        hosts = dict.fromkeys(("sd21", "sscd", "projs", "sembind_dir", "sembind_code"), self.root)
        with self.assertRaisesRegex(ValueError, "full released FID weights SHA-256"):
            run_p1.check_assets(lock, hosts, fid_weights=self.root, fid_lib=self.root,
                                clip_backend="transformers_vitl14", clip_model_dir=self.root)

    def test_fid_constructor_uses_the_explicit_local_weight_path(self):
        path = self.root / "fid.pth"
        path.write_bytes(b"fixture weights")
        torch = Mock()
        original_url_loader = Mock(side_effect=AssertionError("download attempted"))
        inception = SimpleNamespace(load_state_dict_from_url=original_url_loader)
        factory = Mock()

        def construct(*_args, **_kwargs):
            self.assertIs(inception.load_state_dict_from_url("offline only"), torch.load.return_value)
            return factory

        inception.InceptionV3 = Mock(side_effect=construct)
        inception.InceptionV3.BLOCK_INDEX_BY_DIM = {2048: 3}
        models = p1_metrics.MetricModels({"fid": path, "pytorch_fid_lib": self.root}, torch,
                                        p1_metrics.DEFAULT_CLIP_BACKEND)
        with (patch.object(p1_metrics, "FID_WEIGHTS_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()),
              patch.object(p1_metrics, "import_fid_inception", return_value=inception) as import_fid):
            self.assertIs(models.inception(), factory.cuda.return_value.eval.return_value)
        import_fid.assert_called_once_with(self.root)
        inception.InceptionV3.assert_called_once_with([3], resize_input=False, use_fid_inception=True)
        torch.load.assert_called_once()
        self.assertEqual(torch.load.call_args.args[0].read(), path.read_bytes())
        self.assertEqual(torch.load.call_args.kwargs, {"map_location": "cpu", "weights_only": True})
        original_url_loader.assert_not_called()

    def test_transformers_clip_loads_and_processes_both_modalities_offline(self):
        model_loader, processor_loader = Mock(), Mock()
        model = model_loader.from_pretrained.return_value.cuda.return_value.eval.return_value
        processor = processor_loader.from_pretrained.return_value
        processor.side_effect = [SimpleNamespace(to=Mock(return_value={"pixel_values": sentinel.pixels})),
                                 SimpleNamespace(to=Mock(return_value={"input_ids": sentinel.ids,
                                                                     "attention_mask": sentinel.mask}))]
        library = SimpleNamespace(CLIPModel=model_loader, CLIPProcessor=processor_loader)
        torch = Mock()
        models = p1_metrics.MetricModels({"clip": self.root}, torch, "transformers_vitl14")
        with patch.dict(sys.modules, {"transformers": library, "open_clip": None}):
            images, texts = models.clip()
            images([sentinel.image])
            texts(["caption"])
        model_loader.from_pretrained.assert_called_once_with(str(self.root), local_files_only=True, use_safetensors=True)
        processor_loader.from_pretrained.assert_called_once_with(str(self.root), local_files_only=True)
        self.assertEqual(processor.call_args_list[0].kwargs, {"images": [sentinel.image], "return_tensors": "pt"})
        self.assertEqual(processor.call_args_list[1].kwargs, {"text": ["caption"], "return_tensors": "pt", "padding": True,
                                                            "truncation": True, "max_length": 77})
        model.get_image_features.assert_called_once_with(pixel_values=sentinel.pixels)
        model.get_text_features.assert_called_once_with(input_ids=sentinel.ids, attention_mask=sentinel.mask)
        self.assertEqual([c.kwargs for c in torch.nn.functional.normalize.call_args_list], [{"dim": -1}] * 2)

    def test_openclip_is_opt_in_and_default_versions_skip_it(self):
        with patch.object(p1_metrics.MetricModels, "openclip", return_value=sentinel.backend) as openclip:
            models = p1_metrics.MetricModels({}, Mock(), "openclip_vitg14")
            self.assertIs(models.clip(), sentinel.backend)
        openclip.assert_called_once()
        with patch.object(run_p1, "version", return_value="0.1.4") as versions:
            resolved = run_p1.runtime_versions(p1_metrics.DEFAULT_CLIP_BACKEND)
        self.assertNotIn("open_clip_torch", resolved)
        self.assertNotIn("pytorch-fid", [c.args[0] for c in versions.call_args_list])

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
        fake.clip.return_value = Mock(), Mock()
        fake.clip_features.side_effect = lambda _encode, inputs, _bs: np.ones((len(list(inputs)), 4), np.float32)
        fake.lpips_distance.return_value = 0.125
        torch = Mock()
        torch.cuda.get_device_name.return_value = "fixture"
        torch.version.cuda = "fixture"
        identity = {"clip_backend": "openclip_vitg14", "weights": {"fid": "0" * 64, "clip": "1" * 64},
                    "code": {"p1_metrics.py": "fixture"},
                    "runtime": dict.fromkeys(("torch", "torchvision", "Pillow", "pytorch-fid", "open_clip_torch"),
                                             "fixture")}
        configs = {name: {**cfg, "dimensions": 4} for name, cfg in evaluate.METRIC_CONFIG.items()}
        inventory = {"rows": references, "n": 2, "inventory_sha256": manifest.config_sha256(references)}
        with (patch.object(run_p1, "MetricModels", return_value=fake),
              patch.object(run_p1, "measure", side_effect=lambda _torch, action: (action(), {})),
              patch.object(run_p1, "COCO_VAL_IMAGES", 2),
              patch.dict(evaluate.METRIC_CONFIG, configs)):
            args = (self.root / "features", self.root, {"fid_reference": inventory}, rows,
                    releases, {}, identity, torch)
            with self.assertRaisesRegex(ValueError, "requires the verified smoke FID reference cache"):
                run_p1.extract_quality(*args, require_reference_cache=True)
            scores, _, caches = run_p1.extract_quality(*args)
            self.assertEqual(list(scores), list(p1_generation.ARMS))
            np.testing.assert_allclose([scores[arm]["fid"] for arm in p1_generation.ARMS], [0, 1, 4, 9],
                                       atol=1e-12)
            for baseline in p1_generation.ARMS[:2]:
                self.assertEqual(scores[baseline]["paired_against"][baseline]["psnr_db"], run_p1.SELF_PSNR)
                self.assertEqual(scores[baseline]["paired_against"][baseline]["lpips"]["mean"], 0.0)
            self.assertEqual(scores["bare_gspp"]["paired_against"]["unwatermarked_sd21"]["lpips"]["mean"], 0.125)
            self.assertTrue(np.isfinite(
                scores["bare_gspp"]["paired_against"]["unwatermarked_sd21"]["psnr_db"]["mean"]))
            run_p1.check_quality_scores(scores, len(rows))
            self.assertFalse(caches["fid_reference"]["cache_hit"])
            self.assertEqual(caches["fid_reference"]["inventory_sha256"], inventory["inventory_sha256"])
            self.assertTrue(run_p1.extract_quality(*args, require_reference_cache=True)[2]["fid_reference"]["cache_hit"])
            self.assertEqual(fake.fid.call_count, 5)
            with patch.object(run_p1, "psnr", return_value=float("inf")):
                with self.assertRaisesRegex(ValueError, "Invalid paired quality metric"):
                    run_p1.extract_quality(*args, require_reference_cache=True)
            inventory["inventory_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "complete frozen val2017 inventory"):
                run_p1.extract_quality(*args)

    def entry_argv(self):
        argv = []
        for name in ("val-captions", "train-captions", "image-dir", "gate-d-manifest", "asset-lock", "output",
                     "pytorch-fid-lib", "fid-weights"):
            argv.extend([f"--{name}", str(self.root / name)])
        return [*argv, "--smoke"]

    def test_entry_rejects_wrong_host_gpu_and_non_offline_environment_before_io(self):
        argv = self.entry_argv()
        with (patch.dict(run_p1.os.environ, {"HF_HUB_OFFLINE": "0"}, clear=True),
              patch.object(run_p1.sys, "stderr") as stderr,
              patch.object(run_p1, "gate_c_module") as gate,
              patch.object(run_p1, "isolated_output") as output,
              patch.object(run_p1.subprocess, "check_output") as query):
            self.assertEqual(run_p1.main([*argv, "--gpu", "7"]), 1)
            self.assertIn("HF_HUB_OFFLINE", stderr.write.call_args_list[0].args[0])
            for host, gpu in (("196", 2), ("196", 3), ("196", 5), ("196", 7), ("249", 2), ("249", 3), ("249", 6)):
                with self.subTest(host=host, gpu=gpu):
                    stderr.reset_mock()
                    self.assertEqual(run_p1.main([*argv, "--host", host, "--gpu", str(gpu)]), 1)
                    self.assertIn(f"Host {host} permits GPUs", stderr.write.call_args_list[0].args[0])
            gate.assert_not_called()
            output.assert_not_called()
            query.assert_not_called()

    def test_entry_accepts_smoke_on_each_policy_gpu(self):
        argv = self.entry_argv()
        for host in COMPUTE_POLICY.hosts.values():
            slots = run_p1.P1_196_SLOTS if host.host == "196" else host.authorized_gpu_uuids
            python = run_p1.P1_196_PYTHON if host.host == "196" else host.primary_python
            for gpu in slots:
                uuid = host.authorized_gpu_uuids[gpu]
                with (self.subTest(host=host.host, gpu=gpu), patch.object(run_p1.sys, "platform", "linux"),
                      patch.object(run_p1.sys, "executable", python), patch.object(run_p1.sys, "stderr"),
                      patch.object(Path, "is_dir", return_value=True),
                      patch.dict(run_p1.os.environ, {**COMPUTE_POLICY.offline_env, "CUDA_VISIBLE_DEVICES": uuid}, clear=True),
                      patch.object(run_p1, "gate_c_module", side_effect=ValueError("fixture reached")) as gate):
                    self.assertEqual(run_p1.main([*argv, "--host", host.host, "--gpu", str(gpu)]), 1)
                    gate.assert_called_once_with("gateC_core")

    def test_full_shards_partition_all_rows_without_overlap(self):
        rows = [{"sample_id": f"coco:{i}", "image_id": i} for i in range(1000)]
        first, second = (run_p1.shard_rows(rows, slot) for slot in run_p1.P1_196_SLOTS)
        self.assertEqual(first, rows[:500])
        self.assertEqual(second, rows[500:])

    def test_gather_requires_both_receipts_and_verifies_exact_image_inventory(self):
        rows = [{"sample_id": f"coco:{i}", "image_id": i, "seed": i + 100} for i in range(4)]
        uuids = COMPUTE_POLICY.hosts["196"].authorized_gpu_uuids
        run_sha = "1" * 64

        def render(slot):
            shard = self.root / f"gpu{slot}"
            selected = rows[slot * 2:slot * 2 + 2]
            releases = {
                arm: [p1_generation.release_checkpoint(
                    shard / "releases", arm, row, run_sha,
                    lambda: Image.new("RGB", (512, 512), (row["image_id"], 0, 0)))[0] for row in selected]
                for arm in p1_generation.ARMS
            }
            manifest.write_json(shard / "P1_SHARD_DONE", {
                "run_sha256": run_sha, "gpu_slot": slot, "gpu_uuid": uuids[slot], "n_paired": len(selected),
                "release_sha256": run_p1.shard_digest(releases),
            })

        with patch.dict(run_p1.PANEL_SIZES, coco1k=4):
            render(0)
            with self.assertRaises(FileNotFoundError):
                run_p1.gather_shards(self.root, rows, run_sha, uuids)
            render(1)
            merged, receipts = run_p1.gather_shards(self.root, rows, run_sha, uuids)
            self.assertEqual([r["gpu_slot"] for r in receipts], [0, 1])
            for records in merged.values():
                self.assertEqual([r["identity"]["sample_id"] for r in records], [r["sample_id"] for r in rows])
            extra = self.root / "gpu1" / "releases" / p1_generation.ARMS[0] / "extra.png"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "image or ledger inventory differs"):
                run_p1.gather_shards(self.root, rows, run_sha, uuids)
