"""CPU unit tests for ClaimBind v5 (color-priority selection, blur-resilient logic, GrabCut realistic recolor)."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from claimbind.schema import COLORS, Claim, pack_l32, unpack_l32
from claimbind.verifier_v5 import (
    VerifierThresholdsV5,
    _choose_claim_for_candidate_v5,
    apply_realistic_object_recolor,
)


def _mock_cscore(top1: str, p1: float, second: str, p2: float, blip_top1: str, clip_top1: str):
    probs = np.full(len(COLORS), (1.0 - p1 - p2) / max(1, len(COLORS) - 2), dtype=np.float64)
    probs[COLORS.index(top1)] = p1
    probs[COLORS.index(second)] = p2
    probs /= probs.sum()
    return {
        "pred_color": top1,
        "second_color": second,
        "top1_prob": float(probs[COLORS.index(top1)]),
        "margin": float(probs[COLORS.index(top1)] - probs[COLORS.index(second)]),
        "p_fused": probs.tolist(),
        "blip_top1": blip_top1,
        "clip_top1": clip_top1,
    }


class TestClaimBindV5(unittest.TestCase):
    def test_multitoned_motorcycle_commits_color_instead_of_presence(self):
        """Regression test for sample 812610007 (brown/black motorcycle) that fell back to presence in v4!"""
        cand = Claim(cls="motorcycle", kind="color", value="brown", spatial_cell=-1)
        box = {"box": [10, 250, 200, 480], "score": 0.62, "cell": 12, "area": 0.14}
        # Split between brown (0.41) and black (0.37) -> margin=0.04 < v4's 0.08, BUT BLIP+CLIP agree on brown!
        cs = _mock_cscore("brown", 0.41, "black", 0.37, blip_top1="brown", clip_top1="brown")
        cl, q = _choose_claim_for_candidate_v5(cand, box, cs, pres_margin=3.5)
        self.assertIsNotNone(cl)
        self.assertEqual(cl.kind, "color")
        self.assertEqual(cl.value, "brown")
        self.assertEqual(cl.spatial_cell, 12)
        self.assertGreater(q, 2.0)

        # Round-trip pack into L32
        bits = pack_l32([cl])
        self.assertEqual(unpack_l32(bits, spatial_grounded=True), [cl])

    def test_presence_candidate_upgrades_to_color_when_blip_clip_agree(self):
        cand = Claim(cls="bus", kind="presence", value="medium", spatial_cell=-1)
        box = {"box": [80, 120, 320, 340], "score": 0.75, "cell": 5, "area": 0.20}
        cs = _mock_cscore("blue", 0.40, "white", 0.31, blip_top1="blue", clip_top1="blue")
        cl, _ = _choose_claim_for_candidate_v5(cand, box, cs, pres_margin=2.8)
        self.assertIsNotNone(cl)
        self.assertEqual(cl.kind, "color")
        self.assertEqual(cl.value, "blue")

    def test_realistic_grabcut_object_recolor_preserves_exterior_and_shifts_fg(self):
        # Create a 256x256 image with a bright white square object on a dark gray background
        arr = np.full((256, 256, 3), 50, dtype=np.uint8)
        arr[80:180, 90:190] = (235, 235, 235)  # white foreground object
        img = Image.fromarray(arr, mode="RGB")
        box = [70.0, 60.0, 210.0, 200.0]

        recolored = apply_realistic_object_recolor(img, box, target_color="white")
        rec_arr = np.asarray(recolored, dtype=np.uint8)

        # Exterior pixels strictly outside box must be 100% bit-identical!
        self.assertTrue(np.array_equal(rec_arr[:55, :], arr[:55, :]))
        self.assertTrue(np.array_equal(rec_arr[205:, :], arr[205:, :]))

        # Foreground white object must become clearly reddish (R >> G, B)!
        fg_mean = rec_arr[100:160, 110:170].mean(axis=(0, 1))
        self.assertGreater(float(fg_mean[0] - fg_mean[2]), 40.0, f"Expected red shift on fg, got RGB={fg_mean}")

        # Verify threshold defaults tightened cleanly for blur resilience
        th = VerifierThresholdsV5()
        self.assertLess(th.min_box_score, 0.20)


if __name__ == "__main__":
    unittest.main()
