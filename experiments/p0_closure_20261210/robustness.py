"""Gate C PGD and Imprint stress tests with measured PC-aware objectives."""

import math

import numpy as np

from experiments.gateC_confirm_20261203 import gateC_core as core
from experiments.gateC_confirm_20261203.stageC2_pgd_pc import run_pgd_sscd_whitebox, verify_rgb_budget

from .protocol import PROTOCOL, require


def released_q_pgd(ms, base, released, q, budget):
    target = core.binarize_sscd(ms.sscd(released)[None], q)[0]
    return run_pgd_sscd_whitebox(ms, base, target, q, budget, steps=PROTOCOL["pgd_steps"])


def align_pgd(ms, base, released, budget, *, eot=(), weight=0.):
    import torch

    eps = budget / 255.
    raw = ms.image_tensor(base)
    target = torch.from_numpy(ms.sscd(released)).cuda().float()[None]
    current = raw
    steps = PROTOCOL["pgd_steps"]
    draws = PROTOCOL["eot_draws"]
    require(len(eot) == (steps * draws if weight else 0), "Invalid independent EOT draws")
    for step in range(steps):
        current = current.detach().requires_grad_(True)
        x = ms.quantized_rgb(current)
        raw_feature = ms.differentiable_sscd(x)
        objective = (raw_feature * target).sum()
        if weight:
            x_image = ms.as_image(x)
            drifts = []
            for rng_seed in eot[step * draws:(step + 1) * draws]:
                purified = ms.purify(x_image, rng_seed)
                e_pur = ms.differentiable_sscd(ms.forward_rgb(x, purified))
                drifts.append(1. - (raw_feature * e_pur).sum())
            objective = objective - weight * torch.stack(drifts).mean()
        grad = torch.autograd.grad(objective, current)[0]
        require(bool(torch.isfinite(grad).all()), "Nonfinite PGD gradient")
        with torch.no_grad():
            current = (current + eps * PROTOCOL["pgd_step_eps_fraction"] * grad.sign())
            current = torch.clamp(current, raw - eps, raw + eps).clamp(0., 1.)
    return ms.as_image(current)


def joint_imprint(ms, base, cover, released, target_z, budget, weight, purifier_seeds, steps):
    import torch

    target = torch.from_numpy(ms.sscd(released)).cuda().float()[None]
    require(len(purifier_seeds) == steps, "Invalid Imprint purification seed schedule")

    def penalty(x, step):
        feature = ms.differentiable_sscd(x)
        raw_latent = ms.latent_rgb(x)
        with torch.no_grad():
            purified = ms.purify(ms.as_image(x), purifier_seeds[step - 1])
            purified_latent = ms.latent_rgb(ms.image_tensor(purified))
        return 1. - (feature * target).sum() + weight * (raw_latent - purified_latent).square().mean()

    return ms.imprint(cover, target_z, steps, penalty=penalty, center=base, budget=budget)


def evaluate(panel, task, base, cover, image, emb, threshold, *, q, pc_seed, timing, extra, target_z):
    from . import carrier

    case, arm, budget = task
    observed = verify_rgb_budget(base, image, budget)
    key = panel.key(case)
    latent = panel.ms.invert(image)
    target_mse = float(np.mean((latent.astype(np.float64) - target_z) ** 2))
    require(math.isfinite(target_mse), "Nonfinite Imprint readback residual")
    result = panel.score(image, key, carrier.channel(arm), arm, threshold, latent=latent, q=q, pc_seed=pc_seed)
    fidelity = panel.ms.fidelity(cover, image)
    require(all(math.isfinite(v) for v in fidelity.values()), "Nonfinite A2 fidelity")
    return {**result, **fidelity, **timing, **extra, "candidate_rgb_linf_255": observed,
            "budget_255": budget, "target_ddim50_mse": target_mse, "target_sscd_cosine": float(panel.ms.sscd(image) @ emb),
            "cover_uid": panel.source["cross_covers_200"][case.index]["source_id"]}
