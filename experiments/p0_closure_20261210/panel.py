"""Common blind observations and release generation for both P0 tracks."""

from hashlib import sha256
import hmac

import numpy as np

from experiments.gateC_confirm_20261203 import gateC_core as core
from experiments.gateE_sdxl_dct128.protocol import APPD as PC_APPD, DCT as PC_DCT, pc_flag

from . import assets, carrier
from .protocol import APPD, SHELL_DINO, require, with_pc
from .runtime import open_rgb, pixel_sha


def seed_for(*parts):
    text = "|".join(map(str, parts)).encode()
    return int.from_bytes(sha256(b"p0-closure|" + text).digest()[:8], "big") & (2**63 - 1)


class Panel:
    def __init__(self, runtime, ledger, pc, weights, q, source, secret, archive):
        self.ms = runtime
        self.ledger = ledger
        self.pc = pc
        self.weights = weights
        self.q = q
        self.source = source
        self.secret = secret
        self.archive = archive
        self.keys = {}

    def key(self, case, *, frozen=False):
        identity = (frozen, case.block)
        if identity not in self.keys:
            if frozen:
                path = assets.frozen_key_path(case, self.archive)
                assets.pinned(path, assets.FROZEN_KEYS[case.block])
                self.keys[identity] = core.BlindGSPP.load(path)
            else:
                key_id = f"p0-matched-block-{case.block}"
                key_seed = hmac.digest(self.secret, key_id.encode(), "sha256")
                self.keys[identity] = core.BlindGSPP.keygen_fresh(key_id=key_id, secret_entropy=key_seed)
        return self.keys[identity]

    def signs(self, case):
        key = self.key(case)
        return key.encode_signs(case.pos, np.random.default_rng(seed_for("signs", case.uid)))[:2]

    def cover(self, case):
        return open_rgb(assets.cover_path(self.source, case))

    def reprompt(self, case, latent):
        row = self.source["reprompt_i2p_200"][case.index]
        require(row["uid"] == case.uid and row["prompt"], "Reprompt row identity mismatch")
        return self.ms.generate(row["prompt"], latent)

    def sibling(self, case):
        latent = np.random.default_rng(seed_for("sibling", case.uid)).standard_normal((4, 64, 64))
        return self.ms.generate(case.prompt, latent.astype(np.float32))

    def release(self, case, arm, key, signs, ch, draft, payload=None, *, q=None):
        q = self.q if q is None else q
        if payload is None:
            feature = self.ms.feature(draft, arm)
            payload = feature if arm in (APPD, SHELL_DINO) else core.binarize_sscd(feature[None], q)[0]
        e = ch.embed(case.pos, key.k_prng, *signs, payload)
        require(not e["fallback"], f"Insufficient eligible positions for {arm}/{case.id}")
        release = self.ms.generate(case.prompt, e["z_wm"])
        embed = {k: e[k] for k in ("cos_z", "energy_l2_sq", "ll_leak_l2_sq", "ll_leak_frac", "slot_sig", "n_swapped")}
        return release, embed, payload

    def observation(self, image, key, ch, arm, *, latent=None, q=None, pc_seed=None, resampled=None):
        q = self.q if q is None else q
        z = self.ms.invert(image) if latent is None else latent
        feature = self.ms.feature(image, arm)
        row = carrier.observe(z, key, ch, arm=arm, feature=feature, q=q,
                              weights=self.weights, resampled=resampled)
        drift = None
        alert = None
        if pc_seed is not None:
            drift = self.ms.drift(feature, image, arm, q, pc_seed)
            if arm in (APPD, SHELL_DINO):
                alert = pc_flag(PC_APPD, drift, {"ham_bits": self.pc["dinov2_128_ham_q99"]})
            else:
                alert = pc_flag(PC_DCT, drift, {"ham_bits": self.pc["sscd_q128_ham_q99"],
                                                "cos_drift": self.pc["sscd_cos_drift_q99"]})
        return {**row, "pc_alert": alert, "pc_drift": drift,
                "pc_seed": pc_seed, "pixel_sha256": pixel_sha(image)}

    def score(self, image, key, ch, arm, threshold, **options):
        row = self.observation(image, key, ch, arm, **options)
        reference = "Z1_shell" if ch.is_dct else "Z1_all"
        return with_pc(row, threshold, reference, appd=arm == APPD)
