from copy import deepcopy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments.gateC_confirm_20261203.quality_panel import build_manifest as manifest
from experiments.gateC_confirm_20261203.quality_panel import evaluate as quality


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class TestQualityManifest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def fixture(self):
        images = [{"id": i, "file_name": f"{i:012d}.jpg"} for i in range(1, 5001)]
        annotations = [{"id": i, "image_id": i, "caption": "train duplicate" if i == 1 else f"Prompt {i}"}
                       for i in range(1, 5001)]
        annotations += [{"id": 5001, "image_id": 2, "caption": "alternative caption"},
                        {"id": 5002, "image_id": 3, "caption": "train duplicate"}]
        return {"images": images, "annotations": annotations}, {"annotations": [{"caption": " train duplicate "}]}

    def test_4998_is_deterministic_and_pilot_is_nested(self):
        val, train = self.fixture()
        full, stats = manifest.select_coco(val, train, 4998, 20261206)
        pilot, _ = manifest.select_coco(val, train, 1000, 20261206)
        self.assertEqual(stats["eligible_images"], 4999)
        self.assertEqual(stats["eligible_but_unselected"], 1)
        self.assertEqual(full[:1000], pilot)
        self.assertNotIn(1, {r["image_id"] for r in full})
        reversed_val = {"images": val["images"][::-1], "annotations": val["annotations"][::-1]}
        self.assertEqual(full, manifest.select_coco(reversed_val, train, 4998, 20261206)[0])
        authored = [{"image_id": i, "caption_id": 5001 if i == 2 else i} for i in range(2, 5000)]
        full_auth, _ = manifest.select_coco(val, train, 4998, 20261206, authored)
        self.assertIn("alternative caption", {r["prompt"] for r in full_auth})
        authored[0]["caption_id"] = 5002
        with self.assertRaisesRegex(ValueError, "Author caption"):
            manifest.select_coco(val, train, 4998, 20261206, authored)

    def test_manifest_cli_reports_prompt_id_digest_overlap_and_sdp_slot(self):
        val, train = self.fixture()
        val["images"] = val["images"][:3]
        val["annotations"] = [r for r in val["annotations"] if r["image_id"] <= 3]
        original = {"val": val, "train": train,
                    "gate": {"null_2000_disjoint": [{"image_id": "2", "file_sha256": digest("ref2")}],
                             "aux_fit_500": [], "aux_thresh_1000": [{"image_id": 2, "prompt": "Prompt 2"}],
                             "aux_pc_100": []},
                    "proto": {"sources": [{"dataset": "COCO", "source_id": "coco_000000000003",
                                            "prompt": "  PROMPT   3  "},
                                           {"dataset": "SDP", "source_id": "sdp_2", "prompt": "S prompt 2"}],
                              "null_core_200": [], "cross_covers_200": [], "reprompt_i2p_200": []}}
        paths = {k: self.root / f"{k}.json" for k in original}
        for key, value in original.items():
            manifest.write_json(paths[key], value)
        refs = self.root / "refs"
        refs.mkdir()
        for i in range(1, 4):
            (refs / f"{i:012d}.jpg").write_text(f"ref{i}", encoding="utf-8")
        out = self.root / "manifest.json"
        args = ["--val-captions", str(paths["val"]), "--train-captions", str(paths["train"]),
                "--image-dir", str(refs), "--gate-manifest", str(paths["gate"]), "--gate-protocol",
                str(paths["proto"]), "--out", str(out), "--panel", "coco1k"]
        with patch.dict(manifest.PANEL_SIZES, coco1k=2):
            self.assertEqual(manifest.main(args), 0)
            data = manifest.read_json(out)
            self.assertEqual(data["sdp"]["status"], "pending")
            sources = data["gate_c_overlap"]["groups"]["gate_c_sources"]
            self.assertEqual(sources["normalized_coco_prompt"]["sample_ids"], ["coco:3"])
            self.assertEqual(sources["coco_image_id"]["n"], 1)
            null = data["gate_c_overlap"]["groups"]["gate_c_null2000"]
            self.assertEqual(null["coco_image_id"]["sample_ids"], ["coco:2"])
            self.assertEqual(null["reference_sha256"]["sample_ids"], ["coco:2"])
            aux = data["gate_c_overlap"]["groups"]["gate_c_aux_thresh_1000"]
            self.assertEqual(aux["normalized_coco_prompt"]["sample_ids"], ["coco:2"])
            sdp_path = self.root / "sdp.json"
            manifest.write_json(sdp_path, [{"id": i, "prompt": f"S prompt {i}"} for i in range(1000)])
            self.assertEqual(manifest.main([*args, "--sdp-prompts", str(sdp_path)]), 0)
            data = manifest.read_json(out)
            self.assertEqual(data["sdp"]["n"], 1000)
            self.assertEqual(data["gate_c_overlap"]["groups"]["gate_c_sources"]["normalized_sdp_prompt"]["n"], 1)


class TestQualityEvaluator(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        counts = patch.dict(manifest.PANEL_SIZES, coco1k=4)
        counts.start()
        self.addCleanup(counts.stop)
        smaller = {k: {**v, "dimensions": 2} for k, v in quality.METRIC_CONFIG.items()}
        metrics = patch.dict(quality.METRIC_CONFIG, smaller)
        metrics.start()
        self.addCleanup(metrics.stop)
        self.ids = [f"coco:{i}" for i in range(4)]
        self.reference = [
            {"sample_id": k, "prompt": f"prompt {k}", "reference_sha256": digest(f"ref {k}")} for k in self.ids
        ]
        self.manifest = self.root / "manifest.json"
        manifest.write_json(self.manifest, {"schema_version": 1, "quality_panel": "coco1k",
                                           "coco": {"n": 4, "rows": self.reference},
                                           "sdp": {"status": "pending", "n": 0, "rows": []}})
        self.checkpoints = {m: self.root / f"{m}.weights" for m in quality.METRIC_CONFIG}
        for metric, path in self.checkpoints.items():
            path.write_bytes(f"mock {metric} weights".encode())
        self.weights = {m: quality.file_sha256(p) for m, p in self.checkpoints.items()}
        quality.METRIC_CONFIG["clip"]["weight_sha256"] = self.weights["clip"]
        self.manifest_sha = quality.file_sha256(self.manifest)
        self.vectors = np.array([[1, 0], [1, 1], [2, 0], [2, 1]], dtype=np.float32)

    def feature_request(self, role, values=None, method=None, seed=None, ids=None, image_salt=""):
        mode = quality.ROLE_METRICS[role]
        stem = f"{role}-{method}-{seed}-{image_salt}"
        src, req = self.root / f"{stem}.npz", self.root / f"{stem}.json"
        np.savez(src, sample_ids=np.asarray(self.ids if ids is None else ids),
                 features=self.vectors if values is None else values)
        inputs = []
        for ref in self.reference:
            if role == "reference_fid":
                h = ref["reference_sha256"]
            elif role == "clip_text":
                h = digest(ref["prompt"])
            else:
                h = digest(f"generated {method} {seed} {ref['sample_id']} {image_salt}")
            inputs.append({"sample_id": ref["sample_id"], "input_sha256": h})
        obj = {"manifest_sha256": self.manifest_sha, "dataset": "COCO", "role": role, "method": method,
               "seed": seed, "inputs": inputs, "preprocess_config_sha256": quality.config_sha256(quality.METRIC_CONFIG[mode]),
               "weight_sha256": self.weights[mode], "feature_export_sha256": quality.file_sha256(src)}
        manifest.write_json(req, obj)
        return src, req, obj

    def put(self, role, **kwargs):
        src, req, request = self.feature_request(role, **kwargs)
        quality.cache_features(self.manifest, req, src, self.checkpoints[quality.ROLE_METRICS[role]], self.cache)
        return quality.config_sha256(request)

    def test_cache_cli_and_namespace_integrity(self):
        src, req, obj = self.feature_request("reference_fid")
        args = ["cache", "--manifest", str(self.manifest), "--request", str(req), "--features", str(src),
                "--weights", str(self.checkpoints["fid"]), "--cache-dir", str(self.cache)]
        self.assertEqual(quality.main(args), 0)
        identity = quality.config_sha256(obj)
        path = quality.cache_path(self.cache, self.manifest_sha, obj["preprocess_config_sha256"], self.weights["fid"], identity)
        self.assertTrue(path.is_file())
        loaded, values = quality.load_features(self.cache, self.manifest_sha, {"COCO": self.reference},
                                               self.weights["fid"], "reference_fid", identity)
        self.assertEqual(loaded, obj)
        np.testing.assert_allclose(values, self.vectors)
        self.assertEqual(quality.main(args), 0)
        with np.load(path, allow_pickle=False) as saved:
            metadata = saved["metadata"].item()
        np.savez(path, metadata=metadata, sample_ids=np.array(self.ids), features=self.vectors + 1)
        with self.assertRaisesRegex(ValueError, "content digest"):
            quality.load_features(self.cache, self.manifest_sha, {"COCO": self.reference},
                                  self.weights["fid"], "reference_fid", identity)
        self.checkpoints["fid"].write_bytes(b"another checkpoint")
        self.assertEqual(quality.main(args), 1)

    def test_wrong_feature_order_and_preprocessing_rejected(self):
        src, req, obj = self.feature_request("reference_fid", ids=self.ids[::-1])
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            quality.cache_features(self.manifest, req, src, self.checkpoints["fid"], self.cache)
        obj["preprocess_config_sha256"] = "0" * 64
        manifest.write_json(req, obj)
        with self.assertRaisesRegex(ValueError, "preprocessing pin"):
            quality.cache_features(self.manifest, req, src, self.checkpoints["fid"], self.cache)
        self.assertFalse(self.cache.exists())

    def test_sdp_disallows_fid(self):
        _, _, obj = self.feature_request("generated_fid", method="ours", seed=17)
        obj["dataset"] = "SDP"
        with self.assertRaisesRegex(ValueError, "only defined for the COCO"):
            quality.validate_request(obj, {"SDP": self.reference}, "generated_fid", self.weights["fid"])

    def test_evaluate_cli_pairs_seeds_and_applies_margins(self):
        seeds = [17, 4]
        ref = {"COCO": {"fid": self.put("reference_fid"), "clip_text": self.put("clip_text")}}
        groups = {}
        for method in ("base", "ours"):
            groups[method] = {}
            for seed in seeds:
                fid = self.vectors if method == "base" else self.vectors + np.array([1, 0], dtype=np.float32)
                clip = self.vectors if method == "base" else -self.vectors
                groups[method][str(seed)] = {"COCO": {
                    "fid": self.put("generated_fid", values=fid, method=method, seed=seed),
                    "clip_image": self.put("clip_image", values=clip, method=method, seed=seed),
                }}
        plan = {"manifest_sha256": self.manifest_sha, "baseline": "base", "candidate": "ours", "seeds": seeds,
                "weight_sha256": self.weights, "references": ref, "generated": groups,
                "noninferiority_margins": {"coco_fid": 1.1, "coco_clip": 0.01}}
        source, output = self.root / "plan.json", self.root / "score.json"
        manifest.write_json(source, plan)
        args = ["evaluate", "--manifest", str(self.manifest), "--plan", str(source),
                "--cache-dir", str(self.cache), "--out", str(output)]
        self.assertEqual(quality.main(args), 0)
        data = manifest.read_json(output)
        self.assertEqual(set(data["metrics"]), {"coco_fid", "coco_clip"})
        self.assertAlmostEqual(data["metrics"]["coco_fid"]["candidate_minus_baseline"], 1)
        self.assertTrue(data["metrics"]["coco_fid"]["noninferiority_pass"])
        self.assertFalse(data["metrics"]["coco_clip"]["noninferiority_pass"])
        self.assertEqual([v["seed"] for v in data["metrics"]["coco_fid"]["by_seed"]], seeds)
        mismatch = deepcopy(plan)
        mismatch["generated"]["ours"]["17"]["COCO"]["clip_image"] = self.put(
            "clip_image", method="ours", seed=17, image_salt="different",
        )
        manifest.write_json(source, mismatch)
        output.unlink()
        self.assertEqual(quality.main(args), 1)
        self.assertFalse(output.exists())
        del plan["generated"]["ours"]["17"]
        manifest.write_json(source, plan)
        self.assertEqual(quality.main(args), 1)
        self.assertFalse(output.exists())

    def test_fid_singular_covariance_and_seed_interval(self):
        data = np.array([[1, 0], [2, 0], [3, 0]], dtype=np.float32)
        ref = quality.reference_fid_moments(data)
        self.assertEqual(quality.fid_score(ref, data), 0.0)
        self.assertAlmostEqual(quality.fid_score(ref, data * 2), 5.0)
        with self.assertRaisesRegex(ValueError, "distinct seeds"):
            quality.paired_interval({1: 1, 2: 2}, {1: 1, 3: 2}, [1, 2], direction="lower")
        result = quality.paired_interval({1: 0, 2: 0}, {1: 1, 2: 2}, [2, 1], direction="lower", margin=2)
        self.assertAlmostEqual(result["candidate_minus_baseline"], 1.5)
        self.assertGreater(result["ci95"][1], 2)
        self.assertFalse(result["noninferiority_pass"])
