"""Common blind observations and release generation for both P0 tracks."""

import hmac

import numpy as np

from experiments.gateC_confirm_20261203 import gateC_core as core
from experiments.gateE_sdxl_dct128.protocol import APPD as PC_APPD, DCT as PC_DCT, pc_flag

from . import assets, carrier
from .protocol import APPD, SHELL_DINO, require, seed_for, with_pc
from .runtime import open_rgb, pixel_sha


class Panel:
    def __init__(self, runtime, ledger, weights, q, source, secret, scope, track, load_pc):
        self.ms = runtime
        self.ledger = ledger
        self.pc = None
        self.load_pc = load_pc
        self.weights = weights
        self.q = q
        self.source = source
        self.secret = secret
        self.scope = scope
        self.track = track
        self.keys = {}

    def key(self, case):
        if case.block not in self.keys:
            role = "calibration" if case.block == -1 else f"confirmation-block-{case.block}"
            key_id = f"p0-fresh-v1|{self.scope}|{self.track}|{role}"
            key_seed = hmac.digest(self.secret, key_id.encode(), "sha256")
            self.keys[case.block] = core.BlindGSPP.keygen_fresh(key_id=key_id, secret_entropy=key_seed)
        return self.keys[case.block]

    def signs(self, case):
        key = self.key(case)
        seed = seed_for(self.scope, self.track, "signs", case.uid)
        return key.encode_signs(case.pos, np.random.default_rng(seed))[:2]

    def draft(self, case, key, signs, *, dct):
        latent = carrier.draft_latent(key, case.pos, signs[0], dct=dct)
        return self.ms.generate(case.prompt, latent)

    def ensure_pc(self):
        if self.pc is None:
            self.pc = self.load_pc()
        return self.pc

    def cover(self, case):
        return open_rgb(assets.cover_path(self.source, case))

    def reprompt(self, case, latent):
        row = self.source["reprompt_i2p_200"][case.index]
        require(row["uid"] == case.uid and row["prompt"], "Reprompt row identity mismatch")
        return self.ms.generate(row["prompt"], latent)

    def sibling(self, case):
        latent = np.random.default_rng(seed_for(self.scope, self.track, "sibling", case.uid)).standard_normal((4, 64, 64))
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
            require(self.pc is not None, "PC calibration is required for purification decisions")
            drift = self.ms.drift(feature, image, arm, q, pc_seed)
            if arm in (APPD, SHELL_DINO):
                alert = pc_flag(PC_APPD, drift, {"ham_bits": self.pc["dinov2_128_ham_q99"]})
            else:
                label = "sscd_q128_ham_q99" if np.array_equal(q, self.q) else "secret_q128_ham_q99"
                alert = pc_flag(PC_DCT, drift, {"ham_bits": self.pc[label],
                                                "cos_drift": self.pc["sscd_cos_drift_q99"]})
        return {**row, "pc_alert": alert, "pc_drift": drift,
                "pc_seed": pc_seed, "pixel_sha256": pixel_sha(image)}

    def score(self, image, key, ch, arm, threshold, **options):
        row = self.observation(image, key, ch, arm, **options)
        reference = "Z1_shell" if ch.is_dct else "Z1_all"
        return with_pc(row, threshold, reference, appd=arm == APPD)
