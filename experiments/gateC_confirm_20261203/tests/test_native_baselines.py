from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.stats import binom

from experiments.gateC_confirm_20261203.post_gateC_prep import native_baselines as native


class TestNativeGaussianShading(TestCase):
    def test_chacha20_ietf_vectors_at_counter_zero_and_later_block(self):
        # RFC 8439 Appendix A.1, vectors 4 and 5.
        key = native.GSKey(bytes(32), bytes(11) + b"\x02")
        expected = bytes.fromhex(
            "c2c64d378cd536374ae204b9ef933fcd1a8b2288b3dfa49672ab765b54ee27c7"
            "8a970e0e955c14f3a88e741b97c286f75f8fc299e8148362fa198a39531bed6d"
        )
        self.assertEqual(native.chacha20_xor(bytes(64), key), expected)
        later = native.GSKey(b"\x00\xff" + bytes(30), bytes(12))
        expected_block = bytes.fromhex(
            "72d54dfbf12ec44b362692df94137f328fea8da73990265ec1bbbea1ae9af0ca"
            "13b25aa26cb4a648cb9b9d1be65b2c0924a66c54d545ec1b7374f4872e99f096"
        )
        self.assertEqual(native.chacha20_xor(bytes(192), later)[128:], expected_block)

    def test_roundtrip_uses_literal_spatial_tiles_and_fresh_streams(self):
        rng = np.random.default_rng(7117)
        owner = rng.integers(0, 2, (1, 4, 8, 8), dtype=np.uint8)
        key1, key2 = native.GSKey.fresh(), native.GSKey.fresh()
        self.assertNotEqual(key1, key2)
        self.assertEqual((len(key1.stream_key), len(key1.nonce)), (32, 12))
        first = native.gs_encode(owner, key1, rng)
        second = native.gs_encode(owner, key2, rng)
        self.assertEqual(first.shape, (1, 4, 64, 64))
        self.assertEqual(first.dtype, np.float16)
        np.testing.assert_array_equal(native.gs_decode(first, key1), owner[0])
        np.testing.assert_array_equal(native.gs_decode(second[0], key2), owner[0])
        packed = np.packbits(first > 0).tobytes()
        decrypted = np.unpackbits(np.frombuffer(native.chacha20_xor(packed, key1), dtype=np.uint8))
        for ch in range(4):
            for row in (0, 7, 8, 63):
                for col in (0, 7, 8, 63):
                    self.assertEqual(decrypted[ch * 4096 + row * 64 + col], owner[0, ch, row % 8, col % 8])
        self.assertTrue(native.gs_verify(first, owner, key1)["accepted"])

    def test_vote_boundary_and_strict_native_working_point(self):
        key = native.GSKey.fresh()
        tiles = np.zeros((4, 64, 64), dtype=np.uint8)
        for n in range(33):
            row, col = divmod(n, 8)
            if n < 32:
                tiles[0, 8 * row, 8 * col] = 1
            tiles[1, 8 * row + 3, 8 * col + 5] = 1
        ciphertext = native.chacha20_xor(np.packbits(tiles).tobytes(), key)
        latents = 2.0 * np.unpackbits(np.frombuffer(ciphertext, dtype=np.uint8)).reshape(4, 64, 64) - 1.0
        decoded = native.gs_decode(latents, key)
        self.assertEqual(decoded[0, 0, 0], 0)
        self.assertEqual(decoded[1, 3, 5], 1)
        self.assertEqual(decoded.sum(), 1)
        owner = np.zeros(256, dtype=np.uint8)
        at = np.ones(256, dtype=np.uint8)
        at[:181] = 0
        self.assertFalse(native.gs_verdict(at, owner)["accepted"])
        at[181] = 0
        self.assertTrue(native.gs_verdict(at, owner)["accepted"])
        ideal = native.gs_ideal_false_positive_rate()
        self.assertAlmostEqual(float(ideal) / binom.sf(181, 256, 0.5), 1, places=12)
        self.assertAlmostEqual(float(ideal), 5.634806966794138e-12, places=23)

    def test_invalid_material_and_latents_fail_early(self):
        with self.assertRaisesRegex(ValueError, "32-byte"):
            native.GSKey(bytes(16), bytes(12))
        with self.assertRaisesRegex(ValueError, "12-byte"):
            native.GSKey(bytes(32), bytes(8))
        with self.assertRaisesRegex(ValueError, "256 binary bits"):
            native.gs_encode(np.full(256, 1.5), native.GSKey.fresh(), np.random.default_rng(0))
        with self.assertRaisesRegex(ValueError, "finite"):
            native.gs_decode(np.full(native.LATENT_SHAPE, np.nan), native.GSKey.fresh())


class TestNativeSemBind(TestCase):
    def test_released_head_signature_and_two_pass_sign_protocol_on_synthetic_cls(self):
        import torch

        class SyntheticMasker(torch.nn.Module):
            def forward(self, embeddings, *, stage, s):
                if stage != "binarize" or s != 12.0 or torch.is_grad_enabled():
                    raise AssertionError("Expected released binarize call under no_grad")
                torch.testing.assert_close(embeddings.norm(dim=1), torch.ones(len(embeddings)))
                logits = embeddings[:, :1024]
                return ((torch.tanh(s * logits).sign() + 1) // 2).int()

        aux_cls = np.zeros((1, 1536), dtype=np.float32)
        aux_cls[0, :512] = 5
        aux_cls[0, 513:1024] = -8
        masker = SyntheticMasker().eval()
        code = native.sembind_codes(aux_cls, masker)[0]
        self.assertEqual(code.shape, (1024,))
        self.assertEqual(code.sum(), 512)
        self.assertEqual(code[512], 0)
        with self.assertRaisesRegex(ValueError, "eval mode"):
            native.sembind_codes(aux_cls, masker.train())
        perm = native.sembind_permutation(b"synthetic permutation key: 12345")
        rng = np.random.default_rng(234)
        owner = rng.integers(0, 2, native.GS_BITS)
        key = native.GSKey.fresh()
        release = native.gs_sembind_embed(owner, key, code, perm, rng)
        self.assertTrue(native.gs_sembind_verify(release, owner, key, code, perm)["accepted"])
        complement = native.gs_sembind_verify(release, owner, key, 1 - code, perm)
        self.assertFalse(complement["accepted"])
        self.assertEqual(complement["matches"], 0)
        mask = native.sembind_gs_sign_mask(code, np.arange(16384))
        np.testing.assert_array_equal(mask.ravel()[:1024], 1 - 2 * code.astype(np.int8))
        with self.assertRaisesRegex(ValueError, "complete permutation"):
            native.sembind_gs_sign_mask(code, np.zeros(16384, dtype=np.int64))

    def test_pinned_masker_loader_uses_cpu_and_exact_checkpoint(self):
        import torch

        source = (
            "import torch\n"
            "class AttnSupConHashingModel(torch.nn.Module):\n"
            "    def __init__(self, input_dim, feat_dim, hash_dim):\n"
            "        super().__init__()\n"
            "        assert (input_dim, feat_dim, hash_dim) == (1536, 8192, 1024)\n"
            "        self.weights = torch.nn.Parameter(torch.ones(1024))\n"
        )
        with TemporaryDirectory() as temp:
            base = Path(temp)
            code, checkpoint = base / "model.py", base / "masker.pt"
            code.write_bytes(source.encode())
            torch.save({"weights": torch.zeros(1024)}, checkpoint)
            with self.assertRaisesRegex(ValueError, "source SHA-256"):
                native.load_sembind_masker(code, checkpoint)
            with patch.object(native, "SEMBIND_SOURCE_SHA256", sha256(source.encode()).hexdigest()):
                with self.assertRaisesRegex(ValueError, "masker SHA-256"):
                    native.load_sembind_masker(code, checkpoint)
                with patch.object(native, "SEMBIND_MASKER_SHA256", native.file_sha256(checkpoint)):
                    masker = native.load_sembind_masker(code, checkpoint)
                    self.assertFalse(masker.training)
                    self.assertEqual(str(masker.weights.device), "cpu")
                    self.assertFalse(masker.weights.requires_grad)
                    self.assertEqual(torch.count_nonzero(masker.weights).item(), 0)

    def test_channel_hash_control_is_balanced_and_scorer_is_shared(self):
        spec = native.channel_hash_control()
        shared = spec["common"]
        arms = spec["arms"]
        self.assertEqual(shared["payload_bits"], 128)
        self.assertEqual(shared["sign_carrier"], "spatial GS++")
        self.assertFalse(shared["hash_factor_includes_scorer"])
        self.assertIn("hard 128-bit agreement", shared["semantic_scorer"])
        self.assertEqual(len(arms), 4)
        for channel in ("adjswap", "full_reflection"):
            self.assertEqual({arm["hash"] for arm in arms if arm["channel"] == channel},
                             {"sscd_ortho_128", "dinov2_sembind_first128"})
        self.assertTrue(all(arm["channel_config"]["msg_bits"] == 128 for arm in arms))
        self.assertEqual({arm["channel_config"]["kind"] for arm in arms}, {"adjswap", "tripwire_full"})
        self.assertEqual(native.SEMBIND_IMAGE_PROTOCOL["verification"]["inverse_order"], 0)
        self.assertEqual(native.SEMBIND_IMAGE_PROTOCOL["mask_ratio"], 1.0)
