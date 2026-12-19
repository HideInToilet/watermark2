"""CPU unit tests for ClaimBind v6 Blended-Latent Diffusion Editing utilities."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from claimbind.diffusion_edits import (
    OBJECT_SWAP_MAP,
    build_diffusion_recolor_prompt,
    build_diffusion_swap_prompt,
    build_feathered_object_mask,
    composite_local_edit,
    pick_contrasting_color,
)
from claimbind.schema import CLASSES, COLORS


class TestDiffusionEdits(unittest.TestCase):
    def test_swap_map_covers_all_30_classes_and_contrasting_colors_differ(self):
        for cls in CLASSES:
            self.assertIn(cls, OBJECT_SWAP_MAP)
            self.assertNotIn(cls, OBJECT_SWAP_MAP[cls].split())
            p = build_diffusion_swap_prompt(cls)
            self.assertIn(OBJECT_SWAP_MAP[cls], p)
        for col in COLORS:
            c2 = pick_contrasting_color(col)
            self.assertNotIn(col, c2.split())
            p = build_diffusion_recolor_prompt("car", col)
            self.assertIn("car", p)

    def test_feathered_mask_and_composite_preserve_exterior_bit_identically(self):
        rng = np.random.default_rng(7)
        arr = rng.integers(30, 220, size=(512, 512, 3), dtype=np.uint8)
        arr[180:300, 180:300] = np.array([200, 30, 30], dtype=np.uint8)
        orig = Image.fromarray(arr, mode="RGB")
        fake_edit = Image.fromarray(np.full((512, 512, 3), 25, dtype=np.uint8), mode="RGB")

        mask = build_feathered_object_mask(orig, [180, 180, 300, 300], dilate_px=6, feather_sigma=3.0, use_grabcut=True)
        self.assertEqual(mask.shape, (512, 512))
        self.assertGreater(float(mask[240, 240]), 0.8)
        self.assertEqual(float(mask[10, 10]), 0.0)

        comp = composite_local_edit(orig, fake_edit, mask)
        comp_arr = np.asarray(comp, dtype=np.uint8)
        # Far exterior must be 100% bit-identical to original!
        self.assertTrue(np.array_equal(comp_arr[:120, :120], arr[:120, :120]))
        self.assertTrue(np.array_equal(comp_arr[380:, 380:], arr[380:, 380:]))
        # Interior must change substantially
        self.assertGreater(float(np.abs(comp_arr[220:260, 220:260].astype(float) - arr[220:260, 220:260].astype(float)).mean()), 40.0)


if __name__ == "__main__":
    unittest.main()
