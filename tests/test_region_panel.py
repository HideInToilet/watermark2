"""Consistency checks for layout generation, published model references and scoring."""

import hashlib
import json
from pathlib import Path
from unittest import TestCase

import numpy as np
from experiments.region import region_generator as layout

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "reports/region22"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def request(rel):
    return dict(
        tag="position",
        include=[{"class": "banana", "count": 1}, {"class": "apple", "count": 1, "position": [rel, 0]}],
    )


class LayoutTest(TestCase):
    def test_claim_endpoints(self):
        for rel in ("left of", "right of", "above", "below"):
            masks, prompts = layout.layout(request(rel))
            np.testing.assert_array_equal(masks.sum(axis=0), np.ones((1, 64, 64)))
            self.assertEqual(masks[1].sum(), 42 * 29)
            self.assertEqual(masks[2].sum(), 42 * 29)
            axis = 1 if rel in ("left of", "right of") else 0
            centers = [np.argwhere(masks[j, 0]).mean(0) for j in (1, 2)]
            self.assertEqual(centers[0][1 - axis], centers[1][1 - axis])
            self.assertEqual(centers[1][axis] < centers[0][axis], rel in ("left of", "above"))
            self.assertEqual(prompts[1:], ["a photo of a banana", "a photo of an apple"])

    def test_color_names(self):
        q = request("left of")
        q["tag"] = "color_attr"
        del q["include"][1]["position"]
        with self.assertRaises(ValueError):
            layout.layout(q)
        q["include"][0]["color"] = "yellow"
        q["include"][1]["color"] = "orange"
        m, t = layout.layout(q)
        self.assertEqual(t[1:], ["a photo of a yellow banana", "a photo of an orange apple"])
        self.assertEqual(m[1, 0, 32, 16], 1)
        q["include"][1]["class"] = "banana"
        with self.assertRaises(ValueError):
            layout.layout(q)

    def test_initial_draw_only(self):
        class StandIn:
            float32 = np.float32

            class Tensor(np.ndarray):
                def clone(self):
                    return self.copy()

            def as_tensor(self, x, device, dtype):
                return np.asarray(x, dtype=dtype).view(self.Tensor)

        x = np.arange(4 * 64 * 64, dtype=np.float32).reshape(4, 64, 64)
        rng = layout.InitialLatent(StandIn(), x)
        with self.assertRaises(ValueError):
            rng.randn((2, 4, 64, 64), device="cpu")
        v = rng.randn((1, 4, 64, 64), device="cpu")
        self.assertEqual(v.shape, (1, 4, 64, 64))
        np.testing.assert_array_equal(v[0], x)
        self.assertFalse(np.shares_memory(v, x))
        with self.assertRaises(ValueError):
            rng.randn(v.shape, device="cpu")

    def test_agreement(self):
        p = json.loads((HOME / "protocol.json").read_bytes())
        self.assertEqual(
            p["intent"], digest(json.loads((ROOT / "reports/intent/protocol.json").read_bytes()))
        )
        self.assertEqual(
            (p["revision"], p["sha256"], p["background_steps"]),
            (layout.REVISION, layout.SOURCE_SHA, layout.BOOTSTEPS),
        )
        scripts = ROOT / "experiments/region"
        self.assertEqual(set(p["files"]), {"region_generator.py", "run_region_panel.py"})
        for name, h in p["files"].items():
            self.assertEqual(h, sha(scripts / name))
        for kind, filename, key in (
            ("mask", "mask_check.py", "program"),
            ("similarity", "region_similarity.py", "source"),
        ):
            a = json.loads((HOME / f"{kind}_protocol.json").read_bytes())
            self.assertEqual((a["intent"], a["region"]), (p["intent"], digest(p)))
            self.assertEqual(a[key], sha(scripts / filename))
