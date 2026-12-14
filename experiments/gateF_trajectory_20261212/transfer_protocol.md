# Paired transfer and clean utility protocol

## Scope

These follow-ups test a verifier that can only veto a positive decision. The score was chosen after inspecting SD 2.1 Gate D DCT-128 profiles, including clean, Imprint and SD 1.5 Reprompt. Treat all DCT-128 Gate D results as development. On the Appendix D arm the historical outcomes and prompts are known, and the new profiles have yet to be collected. P1 was used for quality metrics, with no previous use of its scores in this study. Record this protocol before collecting the new readouts.

## Two-state veto

For each eligible query reconstruct the expected latent from the decoded sign sequence, PRNG index and payload. For the spatial channel, reconstruct in spatial coordinates first. Transform the template and both states into orthonormal DCT coordinates. Use the seven radial bands in `probe.py`, indexed 0 to 6. Let \(a_j,b_j,c_j\) denote the cosines between initial inversion state and template, initial and final state, and final state and template in band \(j\).

\[
R = \tfrac15\sum_{j=1}^5 \frac{a_j-b_jc_j}
{\sqrt{\max(10^{-12},(1-b_j^2)(1-c_j^2))}},
\qquad
S = c_0 - \tfrac13\sum_{j=3}^5 c_j.
\]

Use \(R+S\) with equal weights. Report \(R\) and \(S\) separately. The implementation rounds the individual cosines and partial cosines to eight decimal places. This test uses the first and last inversion states only. It adds no denoiser pass. The six-state recorder remains enabled for diagnostic reuse.

For each arm and each score, set the threshold at the minimum among all eligible clean Gate C calibration samples from that arm, requiring at least 47 eligible out of 50. Accept if and only if the existing verifier accepts, the reconstruction is eligible and the score reaches this threshold. Report any additional rejections. An existing rejection stays rejected by construction. No training images from a forgery family enter threshold fitting. The development choice of score did use attack results.

## Endpoints

1. Use the original Gate D matched92 post-PC decisions for the Appendix D DINOv2+SemBind-128 arm, with and without the veto. Primary measures are sibling s150 acceptance and clean acceptance. Also report cross s150, s151, nine benign edits, both Reprompt settings, regeneration, VAE, magnitude perturbations and four archived PGD levels. Record disagreements between reconstructed and historical pre-PC decisions. All denominators include decoding failures. The two Imprint checkpoints are correlated. Group uncertainty by eight key blocks of 16. Retain a separate DCT-128 analysis.
2. Replay all 1,000 pairs of clean COCO releases from the P1 panel using the original panel key and plain DDIM50. The main contrast is post-veto versus pre-veto within Appendix D at the original Gate C 47/50 calibration. Also evaluate DCT-128 semantic with and without the veto, and the development trajectory and endpoint readouts, at Gate C 47/50. Report 49/50 and 50/50 for DCT sensitivity only. This study uses pre-PC acceptance throughout P1. It is a single-key check of utility conditional on this panel. Use the one-sided exact 95% binomial upper bound for extra rejections per 1,000 under independent prompt sampling, with 5 percentage points as the margin. Keep the unrounded counts. For comparisons of different methods report both discordant counts.
3. Keep P1 separate from the eight-block analysis. Report the overlap of COCO IDs and normalized captions with Gate D. Never combine P1 clean counts with Gate D attack counts as one test of superiority. The Appendix D implementation is a variant of [Tripwire-WM](https://arxiv.org/html/2611.25226v1). Its results do not establish superiority over the default implementation.

## Interpretation

Any reduction in acceptance on regenerated images requires reporting the intended edit policy. Semantic content drift can be genuine for authorized transformations. No claim of security under an adaptive attacker follows from fixed archives. A paired comparison against the default method and a new independent key and prompt study remain necessary. The primary Gate F discriminant and the two-state veto answer different questions and are reported separately.

## Frozen inputs

- Probe SHA-256 `0185722e0c9deb834f1cfc0645d02dcfabf29007512543f005cc5783c9b9e73f`
- Fitted readouts SHA-256 `f1cd6942e1ecc8b35ea662410549ec20175310724941da0af067494ba71634a0`
- Veto SHA-256 `4fe72c466fc7b39a5a645d2b21f4f66d0bc5cfd0cd0f0b4f2261caee8c59b951`
- P1 worker SHA-256 `f8e715ffc14d986f867245fabc755dbf7852ae4d6d9cfc58c054796f269a2b99`
- Transfer worker SHA-256 `f2b48dcd7bf5bd12dcb47b20db39e92fc10d3bcfb17ff4c94937ce7a4c71d958`
