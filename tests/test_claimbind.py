"""CPU unit tests for ClaimBind (4x4 spatial schema, Goldilocks & PilotSlot exact N(0, I_d) carriers, soft-LLR recovery, SimHash)."""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.stats import kstest

from claimbind.carrier import (
    GoldilocksMidBandCarrier,
    HybridClaimCarrier,
    HybridClaimConfig,
    PilotSlotCarrier,
    PilotSlotConfig,
    SpreadSignXORCarrier,
)
from claimbind.schema import (
    Claim,
    cell_distance_linf,
    format_claim_human,
    pack_l32,
    parse_prompt_candidates,
    point_to_cell_4x4,
    unpack_l32,
)
from claimbind.verifier import GlobalSimHash32


class TestClaimBind(unittest.TestCase):
    def test_l32_spatial_schema_roundtrip(self):
        claims = [
            Claim(cls="truck", kind="color", value="red", spatial_cell=10),
            Claim(cls="person", kind="presence", value="medium", spatial_cell=15),
        ]
        bits = pack_l32(claims)
        self.assertEqual(bits.shape, (32,))
        decoded = unpack_l32(bits, spatial_grounded=True)
        self.assertEqual(decoded, claims)
        self.assertIn("red truck @ lower-mid-center-right (grid 2,2)", format_claim_human(decoded[0]))
        self.assertEqual(point_to_cell_4x4(0.6, 0.6), 10)
        self.assertEqual(cell_distance_linf(0, 5), 1)
        self.assertEqual(cell_distance_linf(0, 10), 2)
        self.assertEqual(cell_distance_linf(0, 15), 3)

        bad = bits.copy()
        bad[0] ^= 1
        with self.assertRaises(ValueError):
            unpack_l32(bad)

    def test_prompt_parser(self):
        cands = parse_prompt_candidates("A documentary photograph of a truck that is painted red beside two green chairs.")
        self.assertGreaterEqual(len(cands), 2)
        self.assertEqual(cands[0], Claim(cls="truck", kind="color", value="red", spatial_cell=-1))
        self.assertEqual(cands[1], Claim(cls="chair", kind="color", value="green", spatial_cell=-1))

    def test_pilot_slot_carrier_exact_gaussian_zero_sign_flip_and_noisy_recovery(self):
        key = b"claimbind_pilotslot_master_key32"
        carrier = PilotSlotCarrier(key, PilotSlotConfig())
        rng = np.random.default_rng(2026)

        all_coords = []
        cos_zs, cos_lows, energies = [], [], []
        for i in range(16):
            draft = carrier.prepare_draft_latent(seed=2000 + i)
            g32 = rng.integers(0, 2, size=32, dtype=np.uint8)
            l32 = pack_l32([Claim("truck", "color", "red", spatial_cell=i % 16)])
            emb = carrier.embed_certificate(draft, g32, l32)

            # ZERO sign flips between Draft and Release!
            self.assertTrue(np.array_equal(np.sign(emb["w_wm"]), np.sign(draft["w_draft"])))
            all_coords.append(emb["z_wm"].reshape(-1))
            cos_zs.append(emb["cos_z"])
            cos_lows.append(emb["cos_low"])
            energies.append(emb["energy_l2_sq"])

            # Clean roundtrip
            dec = carrier.decode_blind(emb["z_wm"])
            self.assertTrue(dec["detected"])
            self.assertTrue(dec["crc_ok"])
            self.assertTrue(np.array_equal(dec["g32_bits"], g32))
            self.assertTrue(np.array_equal(dec["l32_bits"], l32))

        ks_stat, ks_p = kstest(np.concatenate(all_coords), "norm")
        self.assertGreater(ks_p, 0.01, f"PilotSlot z_wm deviated from N(0,1): KS={ks_stat:.5f}, p={ks_p:.4f}")
        self.assertGreater(min(cos_lows), 0.999999)
        self.assertGreater(float(np.mean(cos_zs)), 0.93)
        self.assertLess(float(np.mean(energies)), 2200.0)

        # Harsh noisy channel test (c = 0.55, realistic JPEG25/Blur3 mid-band correlation!)
        exact_ok = 0
        for i in range(25):
            draft = carrier.prepare_draft_latent(seed=3000 + i)
            g32 = rng.integers(0, 2, size=32, dtype=np.uint8)
            l32 = pack_l32([Claim("bus", "color", "blue", spatial_cell=5)])
            emb = carrier.embed_certificate(draft, g32, l32)
            c = 0.55
            z_noisy = c * emb["z_wm"] + math.sqrt(1.0 - c * c) * rng.standard_normal(emb["z_wm"].shape).astype(np.float32)
            dec = carrier.decode_blind(z_noisy)
            if dec["detected"] and dec["crc_ok"] and np.array_equal(dec["g32_bits"], g32) and np.array_equal(dec["l32_bits"], l32):
                exact_ok += 1
        self.assertGreaterEqual(exact_ok, 23, f"Expected >=23/25 noisy PilotSlot recoveries at c=0.55, got {exact_ok}/25")

        # Null rejection (100 random Gaussians -> 0 false detects)
        null_fp = sum(1 for _ in range(100) if carrier.decode_blind(rng.standard_normal((4, 64, 64)).astype(np.float32))["detected"])
        self.assertEqual(null_fp, 0)

    def test_goldilocks_and_simhash(self):
        key = b"claimbind_test_master_key_32bytes"
        carrier = GoldilocksMidBandCarrier(key)
        rng = np.random.default_rng(77)
        draft = carrier.prepare_draft_latent(seed=42)
        g32 = rng.integers(0, 2, size=32, dtype=np.uint8)
        l32 = pack_l32([Claim("car", "color", "blue", spatial_cell=6)])
        emb = carrier.embed_certificate(draft["w_draft"], draft["nonce_u16"], g32, l32)
        dec = carrier.decode_blind(emb["z_wm"])
        self.assertTrue(dec["detected"] and dec["crc_ok"])
        self.assertTrue(np.array_equal(dec["l32_bits"], l32))

        sh = GlobalSimHash32(key)
        s = rng.standard_normal(512)
        c = rng.standard_normal(768)
        g = sh.encode_visual(s, c)
        same = sh.score_visual(g, s + 0.05 * rng.standard_normal(512), c + 0.05 * rng.standard_normal(768))
        self.assertGreater(same["g_match"], 0.90)

    def test_hybrid_v3_carrier_exact_gaussian_l32_and_continuous_global(self):
        key = b"claimbind_hybrid_v3_master_key32"
        hc = HybridClaimCarrier(key, HybridClaimConfig())
        rng = np.random.default_rng(999)
        all_coords, cos_zs, energies = [], [], []
        for i in range(12):
            draft = hc.prepare_draft_latent(seed=4000 + i)
            v_glob = rng.standard_normal(1280); v_glob /= np.linalg.norm(v_glob)
            l32 = pack_l32([Claim("truck", "color", "red", spatial_cell=i % 16)])
            emb = hc.embed_hybrid(draft, v_glob, l32)
            self.assertTrue(np.array_equal(np.sign(emb["w_wm"]), np.sign(draft["w_draft"])))
            all_coords.append(emb["z_wm"].reshape(-1))
            cos_zs.append(emb["cos_z"]); energies.append(emb["energy_l2_sq"])

            # Harsh noise c=0.55 check: exact L32 recovery AND unbiased continuous rho_global!
            c = 0.55
            z_noisy = c * emb["z_wm"] + math.sqrt(1.0 - c * c) * rng.standard_normal(emb["z_wm"].shape).astype(np.float32)
            dec_same = hc.decode_and_score_blind(z_noisy, v_glob)
            self.assertTrue(dec_same["detected"] and dec_same["crc_ok"])
            self.assertTrue(np.array_equal(dec_same["l32_bits"], l32))
            self.assertGreater(dec_same["rho_global"], 0.70)

            v_diff = rng.standard_normal(1280); v_diff /= np.linalg.norm(v_diff)
            dec_diff = hc.decode_and_score_blind(z_noisy, v_diff)
            self.assertLess(dec_diff["rho_global"], 0.25)

        ks_stat, ks_p = kstest(np.concatenate(all_coords), "norm")
        self.assertGreater(ks_p, 0.01)
        self.assertGreater(float(np.mean(cos_zs)), 0.945)
        self.assertLess(float(np.mean(energies)), 1800.0)


if __name__ == "__main__":
    unittest.main()
