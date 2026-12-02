# Exp 2 Summary: Instance-Alignment Ablation & Codex Round-1 Pivot (2026-12-02)

> **Scope & Honest Caveats (Audited with Codex `gpt-6.2-sol high`)**:
> - Dataset: Same frozen `N = 20` pilot prompts (`10 COCO + 10 SDP`) + `100` real MS-COCO Null images (`2,000` cross-pairs; `q99 = 0.2957`, `q999 = 0.4104`) on SD 2.1 (`196` GPU 0).
> - **Oracle Sign Layer**: Exp 2 used ground-truth index `i` and `sigmas[i]` for rapid channel diagnostics. Real end-to-end blind `GS++` (zero oracle index/sign) is moved to Gate A/B on `249` (`GPUs 0-3`).
> - **`same_prompt_imprint` Diagnostic**: Pairs sibling SSCD embeddings with `z_hat_clean` (content-mismatch diagnostic, not live 151-step Adam optimization).
> - **Undetectability Caveat on `LF-Anchor`**: Multi-step `LF-Anchor` modifies Pass-2 sampling (`G_anchor(z_wm, z_ref, y)`), shrinking low-frequency variance by `1 - 2*lam*(1-lam)*(1-rho)` and breaking Tripwire-WM Theorem 4.2 exact undetectability. Therefore `LF-Anchor` is demoted to an **empirical-stealth comparison arm** while provably undetectable `AdjSwap` and `t=T Orthonormal 2D-DCT` become primary candidates in Gate A/B.

## Quantitative Results (`exp2_196_summary.json`, `N = 20`)

| Config | P1->P2 LPIPS | P1->P2 SSCD (min) | CLIP | Clean ECC | Clean SNR | Clean @1%Null | JPEG70 @1% | JPEG25 @1% | Blur3 @1% | Noise005 @1% | Median7 @1% | Resize05 @1% | Regen60 @1% | Cross-Reprompt @1% (Forged) | Scrub `T_pos` [min,max] (Forged) | Reflect05 `T_pos` (Forged/Unv) | Same-Prompt Diag @1% / @0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tail1024_lf_k10_l035_s4` | 0.340 | 0.560 (0.257) | 0.927 | 20/20 | 2.10 | 17/20 | 18/20 | 17/20 | 16/20 | 18/20 | 15/20 | 18/20 | 17/20 | 0/20 (19) | 2.2 [0.6,4.1] (20) | 14.3 (13/6) | 5/20 / 1/20 |
| `tail1024_lf_k15_l050_s4` | **0.309** | **0.599 (0.306)** | **0.932** | 20/20 | 2.12 | **18/20** | **18/20** | **17/20** | **17/20** | **17/20** | **18/20** | **18/20** | **18/20** | **0/20 (19)** | 2.4 [0.1,4.0] (20) | 14.3 (14/6) | 5/20 / 1/20 |
| `tail1024_lf_k15_l050_s8` | 0.358 | 0.511 (0.158) | 0.915 | 20/20 | 2.14 | 14/20 | 14/20 | 14/20 | 13/20 | 12/20 | 14/20 | 14/20 | 14/20 | 2/20 (17) | 2.1 [0.3,3.6] (20) | 14.4 (17/2) | 5/20 / 1/20 |
| `tail2048_128_lf_k15_l050` | 0.330 | 0.590 (0.274) | 0.929 | 20/20 | 2.15 | 17/20 | 17/20 | 16/20 | 17/20 | 17/20 | 17/20 | 17/20 | 17/20 | 0/20 (19) | 1.6 [-0.2,3.9] (20) | 12.3 (13/7) | 5/20 / 1/20 |
| `tail1024_steer_light` | 0.510 | 0.436 (0.183) | 0.882 | 20/20 | 2.07 | 16/20 | 14/20 | 13/20 | 13/20 | 14/20 | 12/20 | 15/20 | 15/20 | 2/20 (18) | 2.2 [0.7,4.1] (20) | 14.8 (18/2) | 5/20 / 1/20 |
| `tail2048_128_steer_light` | 0.565 | 0.342 (0.201) | 0.863 | 20/20 | 2.18 | 8/20 | 7/20 | 9/20 | 6/20 | 7/20 | 5/20 | 7/20 | 9/20 | 1/20 (19) | 1.8 [0.3,3.6] (20) | 12.7 (16/4) | 5/20 / 1/20 |

## Key Takeaways Driving Gate A/B on Server `249`

1. **Zero wrong Polar decodes (`0/1800`)** across all 6 configs and 15 conditions, with `SNR = 2.07–2.18` unaffected by `LF-Anchor`.
2. **Untouched reference coordinates crush `Scrub`** (`T_pos = 1.6–2.4` vs min genuine `8.8–11.0`, `20/20 Forged`), while **`Reflect-0.5`** still left `T_pos = 12.3–14.8` and `2–7/20 Unverified`. Codex Round-1's **2D `(Z1, Z2)` CDF statistic** on untouched reference coordinates cleanly resolves `Reflect-0.5` (`Z1 ≈ 0, Z2 ≈ +110`) vs Genuine (`Z1 ≈ +38, Z2 ≈ +13`) vs Scrub (`Z1 ≈ 0, Z2 ≈ 0`), verified in unit testing.
3. **Commit-then-Steer (`steer_light`)** underperformed `LF-Anchor` (`LPIPS=0.510–0.565`, `SSCD=0.342–0.436`, `Clean @1%=8–16/20`).
4. **Next Decisive Experiment (Gate A/B on `249` GPUs 0–3)**: Test **100% provably undetectable (exact $\mathcal{N}(0, I_d)$ + unmodified native sampler)** **`AdjSwap`** (vs exact-energy **`FarSwap`** causal control) and **`t=T Orthonormal 2D-DCT Basis`** under **real end-to-end blind `GS++`** (zero oracle index/sign) on `N = 50` frozen prompts (`25 COCO + 25 SDP`), comparing plain 50-step DDIM vs 100-step VAE decoder inversion + 50-step DDIM.
