"""CPU unit tests for ClaimBind (schema, exact N(0, I_d) carrier, soft-LLR recovery, SimHash)."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.stats import kstest

from claimbind.carrier import GoldilocksMidBandCarrier, MidBandConfig, SpreadSignXORCarrier, crc16_ccitt
from claimbind.schema import (
    Claim,
    cell_distance_linf,
    format_claim_human,
    pack_l32,
    parse_prompt_candidates,
    point_to_cell_3x3,
    unpack_l32,
)
from claimbind.verifier import GlobalSimHash32


class TestClaimBind(unittest.TestCase):
    def test_l32_spatial_schema_roundtrip(self):
        claims = [
            Claim(cls="truck", kind="color", value="red", spatial_cell=5),
            Claim(cls="person", kind="presence", value="medium", spatial_cell=9),
        ]
        bits = pack_l32(claims)
        self.assertEqual(bits.shape, (32,))
        decoded = unpack_l32(bits)
        self.assertEqual(decoded, claims)
        self.assertIn("red truck @ center (cell 5)", format_claim_human(decoded[0]))
        self.assertEqual(point_to_cell_3x3(0.5, 0.5), 5)
        self.assertEqual(cell_distance_linf(1, 5), 1)
        self.assertEqual(cell_distance_linf(1, 9), 2)

        # Single-bit flip must fail parity/syntax validation
        bad = bits.copy()
        bad[0] ^= 1
        with self.assertRaises(ValueError):
            unpack_l32(bad)

    def test_prompt_parser(self):
        cands = parse_prompt_candidates("A documentary photograph of a truck that is painted red beside two green chairs.")
        self.assertGreaterEqual(len(cands), 2)
        self.assertEqual(cands[0], Claim(cls="truck", kind="color", value="red", spatial_cell=0))
        self.assertEqual(cands[1], Claim(cls="chair", kind="color", value="green", spatial_cell=0))

    def test_goldilocks_carrier_exact_gaussian_and_low_drift(self):
        key = b"claimbind_test_master_key_32bytes"
        carrier = GoldilocksMidBandCarrier(key)
        rng = np.random.default_rng(1234)

        # Collect 16 independent watermarked latents (262,144 coords) for KS exact-Gaussian check
        all_coords = []
        cos_lows = []
        cos_zs = []
        for i in range(16):
            draft = carrier.prepare_draft_latent(seed=1000 + i)
            g32 = rng.integers(0, 2, size=32, dtype=np.uint8)
            l32 = pack_l32([Claim("car", "color", "blue", spatial_cell=(i % 9) + 1)])
            emb = carrier.embed_certificate(draft["w_draft"], draft["nonce_u16"], g32, l32)
            all_coords.append(emb["z_wm"].reshape(-1))
            cos_lows.append(emb["cos_low"])
            cos_zs.append(emb["cos_z"])

            # Clean roundtrip
            dec = carrier.decode_blind(emb["z_wm"])
            self.assertTrue(dec["detected"])
            self.assertTrue(dec["crc_ok"])
            self.assertEqual(dec["flips_used"], 0)
            self.assertTrue(np.array_equal(dec["g32_bits"], g32))
            self.assertTrue(np.array_equal(dec["l32_bits"], l32))

        flat = np.concatenate(all_coords)
        ks_stat, ks_p = kstest(flat, "norm")
        self.assertGreater(ks_p, 0.01, f"Watermarked latent deviates from N(0,1): KS={ks_stat:.5f}, p={ks_p:.4f}")
        self.assertGreater(min(cos_lows), 0.999999)
        self.assertGreater(float(np.mean(cos_zs)), 0.68)

    def test_goldilocks_noisy_recovery_and_null_rejection(self):
        key = b"claimbind_noisy_test_key_00000001"
        carrier = GoldilocksMidBandCarrier(key)
        rng = np.random.default_rng(77)

        # Simulate harsh JPEG25 / Blur3 inversion channel: c = 0.40 (SNR ~ 0.19)
        exact_ok = 0
        n_trials = 30
        for i in range(n_trials):
            draft = carrier.prepare_draft_latent(seed=500 + i)
            g32 = rng.integers(0, 2, size=32, dtype=np.uint8)
            l32 = pack_l32([Claim("truck", "color", "red", spatial_cell=5)])
            emb = carrier.embed_certificate(draft["w_draft"], draft["nonce_u16"], g32, l32)

            c = 0.40
            z_noisy = c * emb["z_wm"] + np.sqrt(1.0 - c * c) * rng.standard_normal(emb["z_wm"].shape).astype(np.float32)
            dec = carrier.decode_blind(z_noisy)
            if dec["detected"] and dec["crc_ok"] and np.array_equal(dec["g32_bits"], g32) and np.array_equal(dec["l32_bits"], l32):
                exact_ok += 1

        self.assertGreaterEqual(exact_ok, 28, f"Expected >=28/30 noisy exact recoveries at c=0.40, got {exact_ok}/30")

        # Null rejection check (100 random Gaussians -> 0 false detects)
        null_fp = 0
        for i in range(100):
            z_null = rng.standard_normal((4, 64, 64)).astype(np.float32)
            if carrier.decode_blind(z_null)["detected"]:
                null_fp += 1
        self.assertEqual(null_fp, 0)

        # Wrong-key rejection
        wrong_carrier = GoldilocksMidBandCarrier(b"different_master_key_999999999999")
        draft = carrier.prepare_draft_latent(seed=42)
        emb = carrier.embed_certificate(draft["w_draft"], draft["nonce_u16"], np.zeros(32, np.uint8), np.zeros(32, np.uint8))
        self.assertFalse(wrong_carrier.decode_blind(emb["z_wm"])["detected"])

    def test_global_simhash_and_spread_xor(self):
        key = b"simhash_key_1234"
        sh = GlobalSimHash32(key)
        rng = np.random.default_rng(9)
        s = rng.standard_normal(512)
        c = rng.standard_normal(768)
        g = sh.encode_visual(s, c)
        same = sh.score_visual(g, s + 0.05 * rng.standard_normal(512), c + 0.05 * rng.standard_normal(768))
        diff = sh.score_visual(g, rng.standard_normal(512), rng.standard_normal(768))
        self.assertGreater(same["g_match"], 0.90)
        self.assertGreater(same["g_soft_cos"], 0.70)
        self.assertLess(abs(diff["g_soft_cos"]), 0.45)

        sp = SpreadSignXORCarrier(key)
        emb = sp.embed_onepass(seed=11, g32_bits=g, l32_bits=np.zeros(32, np.uint8))
        dec = sp.decode_blind(emb["z_wm"])
        self.assertTrue(dec["detected"] and dec["crc_ok"])
        self.assertTrue(np.array_equal(dec["g32_bits"], g))


if __name__ == "__main__":
    unittest.main()
