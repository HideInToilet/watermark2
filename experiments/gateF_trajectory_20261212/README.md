# Gate F | Does a recovered watermark predict the inversion path?

See the [geometry and falsification criteria](mechanism.md), [paired transfer protocol](transfer_protocol.md) and [independent test design](../gateG_transfer_20261212/README.md).

## Research question

For a blind verifier that has decoded the sign payload and the magnitude code, does agreement with the reconstructed carrier **before** the last DDIM step predict instance provenance beyond semantic similarity and terminal alignment? A genuine release couples content and the entire trajectory. An imported watermark may reproduce the endpoint without the same coupling. This is a testable hypothesis.

## Scope and data split

This is exploratory reuse of SD 2.1 archives. Gate D outcomes were already known when the hypothesis was formed. Gate D retains its original 4/6 primary decision. An independent test with fresh images and keys is required for confirmation.

- Fit on Gate C's 40 nested prompts across five keys. Positives include clean and nine published benign transformations. The supervised contrast uses only sibling Imprint s150 as negatives. Cross-cover, Reprompt and PGD are outside fitting.
- Calibrate each score on the 50 separate clean Gate C calibration images at the tightest threshold accepting at least 47/50 before PC, including ties. Count all failures in the denominator. Abort infeasible calibration. Report benign calibration edits separately.
- Evaluate on eight Gate D blocks of 16, counting every scheduled attempt. Reuse the archived PC flags for the corresponding RGB and condition, using the original D2 flags only for its four PGD rows. Report both pre-PC and post-PC results. Compare against SSCD alone at identical calibration, plus the original Gate D DCT-128 and Appendix D comparator at their own frozen points. Do not pool the two inversion tracks or treat repeated edits as independent prompts.

## Measurements and controls

Use the original RGB, the block verifier key, and no ground-truth index, draft, registry or prompt. Recover noiseless signs and the decoded 128 bits, then reconstruct the expected modulated latent using the existing channel. The recovered template differs from the exact initial noise because PRC flips are unknown. Record six states from the same empty-prompt DDIM inversion at 0, 5, 15, 30, 45 and 50 updates. In each radial DCT band compute the cosine to the template, cosine to the final state, partial template correlation conditioning on that endpoint, and RMS. Keep sign failure, veto, and ECC failures as rejections.

Compare the following scores with a common clean gate. Fit a ridge linear discriminant with equal class weight, pooled within-class variance scaling and diagonal regularization 0.1. No tuning on Gate D.

1. Semantic cosine alone.
2. Semantic cosine plus seven endpoint template cosines.
3. Semantic cosine plus unkeyed path features (endpoint self-alignment and RMS).
4. Semantic cosine plus seven endpoint and 35 partial template correlations.
5. All features including semantic cosine. Also report the same full profile without semantic cosine.

The primary development candidate is 4. An advantage shared by 3 may reflect generic image distortion. An advantage shared by 2 does not require trajectory information. Report the dependence on the supervised attack family explicitly.

## Decision and external validation

Evaluate post-PC sibling s150 acceptance, clean acceptance, the nine-edit macro-average and the worst edit. Track alert rates separately from binary rejection. Require a paired lower 95% bound of at least −5 percentage points on clean and on mean edited acceptance versus the comparator before claiming retained usability. Report all failures and per-key paired differences. Treat this as a screen for further research.

For the 100× target, test whether candidate forgery acceptance is at most 0.01 times comparator acceptance at matched genuine utility. A zero numerator is not proof. Specify an independent key and prompt sampling design before testing, address clustering, and report confidence bounds on the risk contrast. When the comparator has no observed successes report absolute rates and uncertainty. No numeric scale is assigned to conceptual novelty.
