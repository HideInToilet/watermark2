import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
from claimbind import carrier as base
from claimbind import conditional as cond

HOME = Path(__file__).resolve().parents[1]


class ConditionalTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)
        self.src = base.HybridClaimCarrier(b"conditional-test")

    def test_projection(self):
        draft = self.src.prepare_draft_latent(seed=35)
        nonce = draft["nonce_u16"]
        v = self.rng.normal(size=12)
        bits = self.rng.integers(0, 2, size=32, dtype=np.uint8)
        emission = self.src.embed_hybrid(draft, v, bits)
        m, d, sign = cond.levels(self.src, nonce)
        sent = np.where(emission["cert48"][:, None] == 1, m + d, m - d) * sign
        observed = base.latent_to_dct(emission["z_wm"].astype(np.float64))[self.src.slot_idx]
        np.testing.assert_allclose(sent, observed, atol=4e-7, rtol=0)
        for pooled in (True, False):
            a = cond.ConditionalReader(self.src, pooled=pooled)
            read = a.decode_and_score_blind(emission["z_wm"], v)
            self.assertTrue(read["detected"] and read["crc_ok"])
            self.assertEqual(read["flips_used"], 0)
            np.testing.assert_array_equal(read["l32_bits"], bits)
            ref = self.src.decode_and_score_blind(emission["z_wm"], v)
            for k in ("z_det", "nonce_hat", "rho_global", "se_global"):
                self.assertEqual(read[k], ref[k])

    def test_partition(self):
        # Compare the grouped sufficient statistics to a literal fit without the scored row.
        m = self.rng.normal(size=(9, 8))
        d = self.rng.normal(size=m.shape)
        y = m + 0.5 * self.rng.normal(size=m.shape)
        cells = self.rng.integers(0, 4, size=m.shape)
        expected = []
        for j in range(len(m)):
            score = 0.0
            for k in range(4):
                other = cells == k
                other[j] = False
                u, v = m[other], y[other]
                pred = np.column_stack((np.ones(len(u)), u))
                a, b = np.linalg.lstsq(pred, v, rcond=None)[0]
                var = np.mean((v - a - b * u) ** 2)
                sel = cells[j] == k
                score += np.sum((y[j, sel] - a - b * m[j, sel]) * d[j, sel] * max(0, b) / var)
            expected.append(score)
        np.testing.assert_allclose(expected, cond.predictive_scores(m, d, y, cells), rtol=1e-10)

    def test_invalid(self):
        r = cond.ConditionalReader(self.src)
        invalid = r.decode_and_score_blind(np.full((4, 64, 64), np.nan))
        self.assertFalse(invalid["detected"] or invalid["crc_ok"])
        with self.assertRaises(ValueError):
            cond.checked_word(np.zeros(32), self.src.cfg)
        with self.assertRaises(ValueError):
            cond.predictive_scores(*[np.ones((4, 4))] * 4)
        with self.assertRaises(ValueError):
            cond.predictive_scores(
                np.ones((5, 5)), np.ones((4, 4)), np.ones((4, 4)), np.ones((4, 4), dtype=int)
            )

    def test_protocol(self):
        cfg = json.loads((HOME / "reports/conditional22/protocol.json").read_bytes())
        for path in ("claimbind/conditional.py", "experiments/region/run_conditional.py"):
            self.assertEqual(
                cfg["scripts"][Path(path).name], hashlib.sha256((HOME / path).read_bytes()).hexdigest()
            )
        for name, sub in (("intent", "intent"), ("region", "region22")):
            meta = json.loads((HOME / "reports" / sub / "protocol.json").read_bytes())
            self.assertEqual(
                cfg[name],
                hashlib.sha256(
                    json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            )
        self.assertEqual(cfg["methods"], ["original", "conditional", "pooled"])


class RecountTest(unittest.TestCase):
    def test_archive(self):
        from experiments import conditional_analysis as c

        out = c.analyze()
        self.assertEqual(out, json.loads((c.HOME / "results.json").read_bytes()))
        overview = (HOME / "README.md").read_text(encoding="utf-8")
        self.assertEqual(overview.count(c.summary(out)), 1)
        primary = out["paired"]["conditional"]["jpeg25"]
        self.assertEqual(
            [primary[k] for k in ("n", "reference", "candidate", "gained", "lost", "groups")],
            [553, 368, 391, 31, 8, 28],
        )
        self.assertEqual([out["final"][k]["joint"] for k in c.METHODS], [111, 119, 115])
        for s in out["final"].values():
            self.assertFalse(any(s["wrong_accepted"].values()))
            for t in ("Natural", "Unsigned", "WrongKey"):
                self.assertEqual(s["accepted"][t], 0)

    def test_groups(self):
        from experiments import conditional_analysis as c

        keys = [0, 1, 20]
        old = dict.fromkeys(keys, 0)
        new = dict.fromkeys(keys, 1)
        t = c.paired(old, new, inference=True)
        self.assertEqual(t["groups"], 2)
        self.assertEqual(t["two_sided_group_sign"], 0.5)
        self.assertEqual(t["percentile_95"], [1.0, 1.0])
        with self.assertRaises(ValueError):
            c.paired(old, {0: 1}, inference=False)
