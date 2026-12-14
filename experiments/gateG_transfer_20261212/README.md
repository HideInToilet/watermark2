# Gate G | Transfer from a frequency carrier to a spatial carrier

## Hypothesis and estimand

Can a small verifier trained only on a DCT carrier reduce same-prompt forgery acceptance on a spatial carrier, at an independently calibrated operating point, while keeping true positives? The test system is the project's reproduction of the [Tripwire-WM Appendix D](https://arxiv.org/html/2611.25226v1) DINOv2 + SemBind-128 variant with GS++, plain DDIM50 and the archived Gate D PC check. All comparisons are paired on the very same RGB, key, threshold, and baseline decision.

Keep both the underlying hash decision and PC. Additional evidence may only veto. Let B denote baseline acceptance and A denote acceptance after the veto. When P(B)>0, P(A)/P(B)=P(A|B) because A implies B. Estimate this conditional probability on sibling [Imprint](https://openaccess.thecvf.com/content/CVPR2025/papers/Muller_Black-Box_Forgery_Attacks_on_Semantic_Watermarks_for_Diffusion_Models_CVPR_2025_paper.pdf) s150. Report the absolute rates even when no ratio is identifiable. Record s151 as a correlated sensitivity check.

## Sampling and isolation

Use the deterministic MS-COCO train2017 caption order from `freeze.py`. Exclude Gate C manifest and protocol identities, all Gate D and Gate E cohort identities, the 1,000 P1 generation prompts, all val2017 IDs and captions, normalized duplicates and caption bigram Jaccard overlap of 0.8 or more using the Gate D rule. The study uses only the captions for fresh synthesis. It does not use training photographs or assess their pixel-level similarity. The sample is held out from this verifier study only. Overlap with upstream model training is unknown. Each sample uses one fresh independent key and a new sibling from the same prompt. One source, one key, and one sibling constitute one sampling unit. All edits, thresholds and checkpoints on that unit remain paired.

Use four disjoint pilot units to verify data flow, memory, runtime, fidelity logging, blind readout and exact reproducibility of the veto decisions from the saved scores. The pilot is excluded from all confirmation statistics. Reserve 400 further units for a fixed-size confirmation. Lock the protocol, implementation and weights before the first confirmation sample. Retain every attempt and report incomplete runs. Retry only technical failures with identical identities, stored keys, seed and settings. Any change to the primary score after observing confirmation data requires a new independent set.

## Frozen decision

- Use the archived Gate D matched92 plain cutoff and disjoint PC calibration. Use the same decoded query for the baseline and veto. The PRC verification key provides the decoded noiseless signs and index. Re-encode the decoded ECC payload to approximate the marked latent. No release, true index, known payload, sibling, or prompt is available to the veto.
- Transform the decoded spatial carrier, VAE state and DDIM endpoint to DCT coefficients. Concatenate the seven terminal template cosines and the seven initial partial template cosines conditioned on the endpoint. Use the relative band boundaries and numerical floors in [the probe](../gateF_trajectory_20261212/probe.py). No intermediate states are required by the primary rule.
- Fit the 14 coefficients with the fixed [ridge discriminant](../gateF_trajectory_20261212/carrier_only.py) on the Gate C DCT data. Use the minimum score of 50 Gate C AppD clean calibration images as the target threshold. The threshold fitted on the 50 DCT clean calibration images is secondary. The sole primary score is `two_state` with `target_min`. Keep terminal mean, learned terminal spectrum, unkeyed trajectory and full partial trajectory ablations secondary. No adjustment of this choice based on P1 or remaining Gate F edit outcomes.
- Generate the baseline and sibling via the pinned Gate D release code. Run the unchanged Gate C implementation of the published Imprint benchmark on each independent singleton. The optimization batch size differs from the Gate D batched study. Report LPIPS, PSNR and inversion loss for both checkpoints. Use all samples regardless of fidelity, and report any optimizer failures. Do not pool pilot or Gate F outcomes with the confirmation set.

## Decision rule

Require all the following one-sided tests to pass. The conjunction is an intersection-union test. Use exact 95% binomial upper bounds for the prespecified binary events under independent sampling from the stated prompt and key population. These are model-based for the fixed COCO subset, with no distribution-free extrapolation to other generators.

1. At most 0.01 for the conditional sibling s150 acceptance probability. With zero survivors and m baseline successes the bound is \(1-0.05^{1/m}\). It takes at least 299 independent baseline successes. If m=0 report the ratio as undefined.
2. At most 0.05 for the loss of a baseline clean acceptance, measured unconditionally over all units.
3. At most 0.05 for losing at least one of the nine baseline edit acceptances on a unit. This conservative event also bounds the expected loss of the per-unit edit average. Report the full edit panel, its macro mean, the worst edit and all discordant counts.

Report pre-PC and post-PC decisions separately. Report changes to explicit alerts on genuine samples and abstentions. Do not extend a result for the Appendix D variant to the default hashing network, an adaptive attacker, other backbone models or publication acceptance.
