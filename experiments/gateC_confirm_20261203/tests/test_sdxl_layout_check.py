from unittest import TestCase

import numpy as np
from scipy.fft import dctn
from scipy.stats import kstest

from experiments.gateC_confirm_20261203.gateC_core import find_same_sign_adj_pairs
from experiments.gateC_confirm_20261203.post_gateC_prep import sdxl_layout_check as sdxl


class TestSDXLLayout(TestCase):
    def test_scaling_cutoff_and_small_grid_matches_gate_c(self):
        small, large = sdxl.SD21_LAYOUT, sdxl.SDXL_LAYOUT
        self.assertEqual(large.shape, (4, 128, 128))
        self.assertEqual(large.dimensions, 65536)
        self.assertEqual(large.adjswap_pairs, 4 * small.adjswap_pairs)
        self.assertEqual(large.dct_slots, 4 * small.dct_slots)
        self.assertEqual(large.dct_radius_min, 48)
        self.assertEqual(large.normalized_dct_cutoff, small.normalized_dct_cutoff)
        np.testing.assert_array_equal(sdxl.dct_shell_mask(large)[:, ::2, ::2], sdxl.dct_shell_mask(small))
        rng = np.random.default_rng(18)
        signs = 2 * rng.integers(0, 2, small.shape) - 1
        np.testing.assert_array_equal(sdxl.adjacent_pairs(signs, small), find_same_sign_adj_pairs(signs))

    def test_adjswap_4096_pairs_are_adjacent_disjoint_and_energy_exact(self):
        rng = np.random.default_rng(2001)
        source = rng.standard_normal(sdxl.SDXL_SHAPE)
        bits = rng.integers(0, 2, 4096)
        changed = sdxl.apply_adjswap(source, bits, 77)
        pairs = changed.slots
        self.assertEqual(pairs.shape, (4096, 2))
        self.assertEqual(len(set(pairs.ravel())), 8192)
        coords = np.array(np.unravel_index(pairs, source.shape))
        np.testing.assert_array_equal(coords[0, :, 0], coords[0, :, 1])
        np.testing.assert_array_equal(abs(coords[1:, :, 0] - coords[1:, :, 1]).sum(axis=0), np.ones(4096))
        np.testing.assert_array_equal(coords[1:, :, 0] // 2, coords[1:, :, 1] // 2)
        np.testing.assert_array_equal(np.sign(source.ravel()[pairs[:, 0]]), np.sign(source.ravel()[pairs[:, 1]]))
        moved = pairs[bits == 1]
        inverse = sdxl.apply_adjswap(changed.latent, bits, 77)
        np.testing.assert_array_equal(inverse.slots, pairs)
        np.testing.assert_array_equal(inverse.latent, source)
        np.testing.assert_array_equal(np.sort(source.ravel()), np.sort(changed.latent.ravel()))
        expected = 2 * np.sum(np.diff(source.ravel()[moved], axis=1) ** 2)
        self.assertAlmostEqual(changed.energy_l2_sq, expected, places=9)
        np.testing.assert_allclose(sdxl.haar_ll(source), sdxl.haar_ll(changed.latent), atol=1e-14, rtol=0)
        self.assertLess(changed.haar_ll_leak_l2_sq, 1e-22)

    def test_written_sign_mismatch_can_leak_to_haar_ll(self):
        rng = np.random.default_rng(2019)
        source = rng.standard_normal(sdxl.SDXL_SHAPE)
        signs = np.sign(source)
        bits = np.ones(4096, dtype=np.uint8)
        first = sdxl.apply_adjswap(source, bits, 77)
        j, k = first.slots[0]
        flipped = source.copy()
        flipped.ravel()[j] *= -1
        changed = sdxl.apply_adjswap(flipped, bits, 77, noiseless_signs=signs)
        np.testing.assert_array_equal(changed.slots, first.slots)
        leak = (abs(source.ravel()[j]) - abs(source.ravel()[k])) ** 2
        self.assertAlmostEqual(changed.haar_ll_leak_l2_sq, leak, places=11)
        self.assertAlmostEqual(changed.energy_l2_sq, first.energy_l2_sq, places=9)

    def test_marginal_gaussian_ks_and_moments_sanity(self):
        for seed in (2001, 5977, 10002):
            rng = np.random.default_rng(seed)
            source = rng.standard_normal(sdxl.SDXL_SHAPE)
            padded = rng.integers(0, 2, 4096)
            out = sdxl.apply_adjswap(source, padded, seed + 101).latent
            self.assertLess(kstest(out.ravel(), "norm").statistic, 0.009)
            self.assertLess(abs(float(out.mean())), 0.02)
            self.assertLess(abs(float(out.var()) - 1.0), 0.03)
            self.assertAlmostEqual(float(out.mean()), float(source.mean()), places=14)
            self.assertAlmostEqual(float(out.var()), float(source.var()), places=14)

    def test_dct_reflection_stays_in_scaled_shell_and_preserves_parseval_energy(self):
        source = np.random.default_rng(42).standard_normal(sdxl.SDXL_SHAPE)
        changed = sdxl.apply_dct_shell(source, np.ones(8192, dtype=np.uint8), slot_seed=121)
        self.assertEqual(len(np.unique(changed.slots)), 8192)
        shell = sdxl.dct_shell_mask().ravel()
        self.assertTrue(shell[changed.slots].all())
        low = dctn(changed.latent - source, axes=(1, 2), type=2, norm="ortho").ravel()
        np.testing.assert_allclose(low[~shell], 0, atol=1e-12, rtol=0)
        self.assertAlmostEqual(float(low @ low), changed.energy_l2_sq, places=9)
        self.assertGreater(changed.haar_ll_leak_l2_sq, 0)
        unchanged = sdxl.apply_dct_shell(source, np.zeros(8192, dtype=np.uint8), slot_seed=121)
        np.testing.assert_array_equal(unchanged.latent, source)
        np.testing.assert_array_equal(unchanged.slots, changed.slots)

    def test_gspp_half_dimensions_and_ideal_threshold_scope(self):
        result = sdxl.sdxl_gspp_layout()
        self.assertEqual((result["prc_half"], result["gs_half"], result["owner_repetitions"]), (32768, 32768, 128))
        self.assertEqual(result["proposed_raw_match_min"], 16815)
        self.assertLess(result["ideal_iid_single_key_tail"], 1e-6)
        self.assertGreater(sdxl.ideal_raw_match_tail(16814, 32768), 1e-6)
        self.assertEqual(result["status"], "geometry_only")
        self.assertIn("empirical", result["requirements"])
        with self.assertRaisesRegex(ValueError, "within the sign half"):
            sdxl.ideal_raw_match_tail(65537, 65536)

    def test_invalid_sdxl_shapes_and_infeasible_pair_inputs_refuse(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            sdxl.apply_adjswap(np.ones((4, 64, 64)), np.ones(4096), 7)
        with self.assertRaisesRegex(ValueError, "padded binary"):
            sdxl.apply_adjswap(np.ones(sdxl.SDXL_SHAPE), np.ones(64), 7)
        with self.assertRaisesRegex(ValueError, "Insufficient eligible"):
            sdxl.apply_adjswap(np.ones(sdxl.SDXL_SHAPE), np.ones(4096), 7)
