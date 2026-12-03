# Codex Round-4 Audit: Completed Stage C0 Evidence & Stage C1 Confirmation Lock (`gpt-6.2-sol`, `high`)

All three Stage C0 result artifacts are now archived in `experiments/gateC_confirm_20261203/stageC0_results/` for your direct inspection and independent reconciliation:
1. `stageC0_results/scrubmag_3boundary_report.json` (100% complete on `dev50`, N=50 × 3 arms)
2. `stageC0_results/dist_asym_unified_audit.json` (100% complete on `dev50`, N=50 × 6 arms × 12 genuine conditions through unified `gateC_core.verify_sample_blind`)
3. `stageC0_results/imprint_pilot_tripwire_appD_dinov2_128.json` (100% complete on `dev50` pilot `N=4` `[0,1,25,26]` for official **Tripwire-WM Appendix D `DINOv2 + SemBind_128`** across Clean, Live 150/151-step Same-Prompt Sibling Imprint, and Live 150/151-step Cross-COCO Imprint under BOTH Plain DDIM50 and VAE100+DDIM50)

*(Note: Execution moved to Server `249` GPUs 5 & 7 per user instruction; an overnight server restart paused the remaining Stage C0 arms (`adjswap` / `dct` `N=4` pilot & 2-img FP32 parity), and GPUs 4/5/7 are currently running the user's `llama.cpp`, so we are auditing Stage C0 and locking Stage C1 cleanly before requesting the next idle GPU window.)*

---

## 1. Summary of Completed Stage C0 Findings (Zero Touch on `cal50` / `confirm100`)

### Finding A: Exact Root-Cause Proof of the `ScrubMag` Sign-Error Magnitude Side Channel (`scrubmag_3boundary_report.json`)
- **Boundary 1 (Clean Inversion Sign-Error Stratification by Original Written Magnitude)**:
  - Smallest 20% original written magnitudes (`Q0`): clean DDIM inversion flips sign **`40.89%` (`AdjSwap-64`), `42.25%` (`DCT-128`), `41.35%` (`Tripwire-Full`)**.
  - Largest 20% original written magnitudes (`Q4`): sign-error rate is only **`3.33%`, `1.98%`, `3.07%`**.
  - Therefore, replacing ALL 16,384 magnitudes with fresh i.i.d. `|N(0,1)|` while retaining `sign(w_hat_clean)` still leaves conditional signed expectation $\sqrt{2/\pi}(1 - 2p_j(|z_{\text{wm},j}|))$ strongly correlated with the original magnitude!
- **Boundary 2 (Pre-Generation Scrubbed Latent `w_sm`) & Boundary 3 (Post-Generation Reopened PNG with SHA-256)** — Attack vs **Isolated Oracle Control** (exact same fresh `|N(0,1)|` draw, replacing ONLY `sign(w_hat_clean)` with true written signs `sigma_written`):
  - `tripwire_full_128`:
    - B2 (pre-gen): **Attack `50/50 (100%)` exact original commitment recovered (`LLR_align = +0.2223, t = +30.07`)** vs **Oracle `0/50` (`+0.0073, t = +0.14`)**.
    - B3 (post-PNG): **Attack `28/43` exact recovered (`+0.1237`)** vs **Oracle `0/50` (`+0.0019`)**.
  - `dct_tail_r24_2048_128`:
    - B2: **Attack `41/50` (`t = +16.91`)** vs **Oracle `0/50` (`t = +0.19`)**.
    - B3: **Attack `10/44` (`Z1_max = 3.70 < 5.0`)** vs **Oracle `0/50` (`Z1_max = 1.82`)**.
  - `adjswap_tail_1024_64`:
    - B2: **Attack `25/50` (`t = +11.43`)** vs **Oracle `0/50` (`t = +0.07`)**.
    - B3: **Attack `9/44` (`Z1_max = 2.65 < 5.0`)** vs **Oracle `0/50` (`Z1_max = 1.96`)**.
  - **Security Consequence**: Tripwire-WM's assumption that magnitude scrubbing destroys ECC fails empirically (`50/50` pre-gen, `28/43` post-PNG). In our sparse/local channels, applying the **`Z1 < 5.0` untouched-reference-field veto unconditionally on every sign-layer hit** (even when CRC passes) catches **100%** of ScrubMag attacks (`Z1_max = 2.65` on AdjSwap-64, `3.70` on DCT-128). *(Note: on AdjSwap-64 B2 Oracle, one image hit the `1e-4` variance clamp on `nu2_diff_half` because true written signs had zero sign-flip noise on synthetic half-normal `m_fresh`, producing large unclipped mean LLR with `t = +0.07` and `0/50` recovery.)*

### Finding B: Unified-Ledger Re-Audit on `dev50` (`dist_asym_unified_audit.json`, Corrected `std=0.01/0.05` Noise & Published Tripwire-5 with `Median7`)
- Across all 6 arms × 12 genuine conditions (`3,600` blind RGB verifications through `gateC_core.verify_sample_blind`): **0 wrong index decodes, 0 wrong ECC decodes, 100.00% `slot_sync_exact == idx_exact`, 0 genuine vetoes (`Z1 < 5.0`)**.
- **Exact Per-Image Energy & 2×2 Haar-LL Leakage**:
  - `adjswap_tail_1024_64`: `||z'-z||^2 = 2111.1 ± 101.9`, **Haar-LL leak = `0.87%`** (`18.8/1024 = 1.84%` PRC-mismatch pairs).
  - `farswap_tail_1024_64`: `||z'-z||^2 = 2085.4 ± 92.0`, **Haar-LL leak = `25.19%`** (**29× higher**).
  - `dct_tail_r24_2048_128`: `||z'-z||^2 = 3197.2 ± 87.8`, Haar-LL leak = `17.29%` (because 2D-DCT `r ∈ [24, 32)` still projects onto 2×2 box averages!).
  - `tripwire_full_128`: `||z'-z||^2 = 11032.4 ± 159.7`, Haar-LL leak = `25.12%`.
- **Unified `S_sym` -> `S_asym` Gains (Dev `@1%` Null Cutoffs, Published Tripwire-5 = `jpeg70, blur3, noise001, median7, resize05`)**:
  - **`adjswap_tail_1024_64`**: Clean `45/50 -> 49/50 (98%)` | **Tripwire-5 `81.6% -> 88.8%` (+7.2 pp)** | **Dist9 `73.8% -> 80.9%` (+7.1 pp)** | `vae_rt 47/50 (94%)` | `regen_s06 47/50 (94%)` | **`minGenZ1 = 10.72` (0 veto)**.
  - **`farswap_tail_1024_64`**: Clean `29/50 -> 31/50 (62%)` | Tripwire-5 `48.0% -> 54.4%` (**-34.4 pp vs AdjSwap!**) | Dist9 `42.0% -> 46.9%` (**-34.0 pp vs AdjSwap!**) | `minGenZ1 = 11.50` (0 veto).
  - **`dct_tail_r24_2048_128`**: Clean `46/50 -> 49/50 (98%)` | **Tripwire-5 `88.8% -> 92.8%` (+4.0 pp)** | **Dist9 `82.9% -> 86.9%` (+4.0 pp)** | `vae_rt 49/50 (98%)` | `regen_s06 45/50 (90%)` | **`minGenZ1 = 8.04` (0 veto)**.
  - **`dct_tail_r24_1024_64`**: Clean `43/50 -> 47/50 (94%)` | **Tripwire-5 `84.8% -> 92.0%`** | **Dist9 `77.6% -> 85.6%`** | `minGenZ1 = 6.88` (0 veto).
  - `tripwire_full_128` (SSCD): Clean `21/50 -> 21/50 (42%)` | Tripwire-5 `31.6% -> 40.4%` | Dist9 `30.9% -> 37.6%`.
  - `native_gspp` (Registry UB): Clean `50/50 (100%)` | Tripwire-5 `96.8%` | Dist9 `90.4%`.

### Finding C: Live 150/151-Step Imprint on Official `Tripwire-WM Appendix D (DINOv2 + SemBind_128)` (`imprint_pilot_tripwire_appD_dinov2_128.json`)
- Verified faithful reproduction on `dev50` pilot (`pos = [0, 1, 25, 26]`, 2 COCO + 2 SDP, `p_j` fitted on disjoint remaining 46 `dev50` pairs via Algorithm 3, `th94 = 11.94`, `th90 = 34.78`):
  - **Clean**: `4/4` idx & ECC; `score_prim = [+63.34, +49.68, +28.67, +73.46]` (mean **`+53.79`**); `@94%: 4/4 WM`, `@90%: 3/4 WM, 1/4 Forged` (identical on Plain DDIM50 & VAE100+DDIM50).
  - **Cross-COCO Live 150-Step Imprint** (`PSNR = 22.48 dB, LPIPS = 0.223, post-loss = 0.186`): `4/4` idx & ECC; `score_prim = [-80.02, -85.77, -55.98, -83.35]` -> **`0/4` Accept, `4/4 (100%)` Alert `Forged`** on Plain DDIM50, VAE100+DDIM50, and 151-step! (Matches Tripwire-WM Table 7!)
  - **Same-Prompt Sibling Live 150/151-Step Imprint** (`PSNR = 20.79 dB, LPIPS = 0.192, post-loss = 0.213`): `4/4` idx & ECC; `score_prim = [+76.37, +65.27, +44.88, +59.61]` (mean **`+61.53` > genuine Clean mean `+53.79`!!**) -> **`4/4 (100%)` ACCEPTED as `Watermarked`, `0/4 (0%)` Alerted as `Forged`** on Plain DDIM50, VAE100+DDIM50, `@94%`, `@90%`, and 151-step!

### Finding D: Exact Measured RTX 3090 Runtime for 150/151-Step Adam Imprint & Provenance Audit
- Measured on RTX 3090:
  - Optimized `bf16` direct-cast + `channels_last` + `unckpt_tail=2` (`bs=4` / `bs=8`): **`406–435 s/img` (`~6.9 min/img`, peak `10.1–13.6 GB VRAM`)**, converging cleanly to `loss_150 = 0.186–0.213`, Cover `PSNR = 20.8–22.5 dB`, `4/4` blind index+ECC recovery.
  - Pure `fp32` UNet (`bs=2`): **`1,419 s/img` (`23.6 min/img`, `3.5×` slower)**.
- Provenance check completed: `frozen_prompts_20` has **0 overlap** with `cal50` and **0 overlap** with `confirm100`; `cross_covers_200` 200/200 SHA-256 verified; `null_2000_disjoint_249.json` (`2,000` unique photos from `coco_test2017_official/test2017`) verified **0 overlap** with `protocol.json`, `cross_covers_200`, `null_core_200`, and historical `null_2000.json`; public frozen `Q64`/`Q128` hashed in `gateC_manifest_v1.json`.

---

## 2. Four Concrete Questions for Your Round-4 Audit & Stage C1 Lock

1. **Audit of the 3 Completed Stage C0 JSONs**:
   Please directly inspect `stageC0_results/scrubmag_3boundary_report.json`, `stageC0_results/dist_asym_unified_audit.json`, and `stageC0_results/imprint_pilot_tripwire_appD_dinov2_128.json`. Are there ANY accounting flaws, implementation bugs, or subtle confounders in our `ScrubMag` proof, unified `S_asym` distortion audit, or `Tripwire-WM Appendix D` live Imprint reproduction?
2. **Preregistered Live Imprint Sample Size (`N`) Under Exact RTX 3090 Wall-Clock Budget (`~6.9 min/img` per GPU -> `~3.45 min/img` across 2 GPUs)**:
   - Full `confirm100` (`N=100` across 5 key blocks) for ALL non-Imprint evaluations (Clean, Tripwire-5, Dist9, VAE-RT, Regen06, SD 2.1 I2P Reprompt, ScrubMag, ScrubQ25, Reflect05 + matched VAE100 track) across all 8 core arms takes only **~2.5 hours** on 2× RTX 3090 -> we definitely run **full `N=100`**!
   - For **Live 150/151-Step Adam Imprint** (Same-Prompt Sibling + Cross-COCO):
     - Running **full `N=100` × 2 strata** on 5 arms = 1,000 Imprints = **~57 hours** on 2× RTX 3090.
     - Running **balanced `N=40` (`4 COCO + 4 SDP` per block × 5 independent key blocks = 20 COCO + 20 SDP, `bs=8` = 1 exact batch/block!) × 2 strata** on 5 arms (`adjswap_tail_1024_64`, `dct_tail_r24_2048_128`, `tripwire_appD_dinov2_128`, `tripwire_full_sscd_128`, `farswap_tail_1024_64`) = 400 Imprints = **~23 hours**, OR **full `N=100` (`50 COCO + 50 SDP` across 5 key blocks)** on the **2 headline arms (`adjswap_tail_1024_64` vs `tripwire_appD_dinov2_128`, ~23 hours)** PLUS **balanced `N=40` (or `N=50`, 5 COCO + 5 SDP per block)** on the 3 companion/control arms (`dct_tail_r24_2048_128`, `tripwire_full_sscd_128`, `farswap_tail_1024_64`)!
     - **Which exact preregistered Imprint cohort size (`N=100` for headline pair + `N=40` for controls, OR unified `N=50` [5 COCO + 5 SDP × 5 blocks] across all 5 arms, OR `N=100` Sibling + `N=50` Cross-COCO)** gives the strongest statistical power & cleanest reviewer defense without sequential-peeking issues?
3. **Finishing Remaining Stage C0 Checks Before Unblinding `cal50` / `confirm100`**:
   Once GPUs 5 & 7 are free, should we finish the remaining ~1.5 hours of Stage C0 (`adjswap_tail_1024_64` & `dct_tail_r24_2048_128` `N=4` live Imprint pilot + 2-img BF16 vs FP32 parity) BEFORE launching `fit_tripwire_aux` + `run_cal50` + `confirm100`?
4. **Code Check of `stageC1_confirm100_runner.py`, `stageC2_pgd_pc.py`, `stageC3_null2000_audit.py`**:
   Please spot-check our updated Server `249` scripts in `experiments/gateC_confirm_20261203/` for any subtle bug (e.g., `Single-Pass Registry` calibration on `cal50` off-diagonal pairs, `aux_fit_500` + `aux_thresh_500`, `unckpt_tail=2` gradient flow, `PC` purification `strength=0.05` with `num_inference_steps=200` on DPM-Solver vs DDIM!).

Be ruthless, concise, and mathematically concrete!
