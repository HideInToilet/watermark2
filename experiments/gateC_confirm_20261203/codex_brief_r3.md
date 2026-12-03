# Codex Round-3 Co-Design & Pre-Confirmation Lock (`gpt-6.2-sol`, `high`)

We are taking over from Gate A/B (`commit 66a7aad`) and moving execution to **Server `196`, single idle GPU 0** (`RTX 3090 24 GiB`, UUID `GPU-71ab6141-d73f-bb46-c691-043588feffa4`, strictly GPU 0 only; Server `249` GPUs are NOT touched).

## 1. Verified Server `196` Environment & Split Hygiene Audit

1. **Server `196` software & local weights (already verified)**:
   - Python `3.10.20` (`/data/liyanlei/envs/stego_attack/bin/python`), `torch 2.3.1+cu121`, `diffusers 0.29.2`, `transformers 4.41.2`, `accelerate 0.30.1`, `lpips`, `scipy 1.15.2`, `timm 0.6.7`, `galois 0.4.1`, `ldpc 0.1.51`, `cryptography 49.0.0`, 80 CPUs, 5.1 TB free `/data`.
   - Local SD 2.1 base (`/data/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base`): `scheduler_config.json` is byte-for-byte identical to `249`'s `Manojb--stable-diffusion-2-1-base` (`prediction_type=epsilon`, `beta_start=0.00085`, `beta_end=0.012`, `steps_offset=1`).
   - Local SD 1.5 (`models--runwayml--stable-diffusion-v1-5`), `sscd_disc_mixup.torchscript.pt`, AlexNet LPIPS, and `coco2017/val2017.zip` (5,000 real COCO images) + `annotations_trainval2017.zip`.
   - Read-only assets synced from `249` to `/data/liyanlei/watermark2_exp/gateC_assets/`: `unified_n200_v1/protocol.json`, `null_2000.json`, the 200 `cross_covers_200` JPGs, `models/sembind/` (`dinov2-giant` + `sembind_masker.pth`, 5.1 GB), `third_party/SemBind/model.py`, and `gateAB_dev50` (`shared_prep` + saved `dev50` arm PNGs for Stage C0 diagnostics).

2. **Verified Split Disjointness on `unified_n200_v1/protocol.json`**:
   - `dev50 = [0:25] + [100:125]` (25 COCO + 25 SDP)
   - `cal50 = [25:50] + [125:150]` (25 COCO + 25 SDP)
   - `confirm100 = [50:100] + [150:200]` (50 COCO + 50 SDP, split into 5 balanced key blocks of 10 COCO + 10 SDP with fresh per-block secret keys)
   - Verified **0 overlap** across `(dev, cal, confirm)` in both `sources.prompt` (`200/200` unique) and `sources.source_id` (`200/200` unique). `cross_covers_200` (`200/200` unique) has **0 overlap** with `null_core_200` and `null_2000`. `reprompt_i2p_200` has `200/200` unique prompts.
   - **Important leakage catch**: `null_core_200` IS `null_2000[0:200]` (all 200 overlap), and Gate B used `null_core_200[:100]`. Therefore, for Gate C's `Null-2000` real-photo RGB FP audit, we will draw 2,000 deduplicated real COCO photos **strictly disjoint** from `cross_covers_200` and `null_core_200` (using `coco2017/val2017.zip` on `196`, verifying 0 `source_id`/`sha256` overlap with `protocol.json`).

---

## 2. Proposed Staged Execution Plan on Single GPU (`196` GPU 0) — Requesting Ruthless Audit & Sign-Off

### Stage C0: Pre-Confirmation Audit & End-to-End Pipeline Validation (STRICTLY on `dev50`, ZERO touch on `cal50`/`confirm100`, ~30 min)
Before unblinding `cal50`/`confirm100`, we execute three mandatory audits from your Round-2 review:
1. **ScrubMag 3-Boundary Root-Cause Trace** on the saved `dev50` images of `adjswap_tail_1024_64`, `dct_tail_r24_2048_128`, and `tripwire_full_128`:
   - Trace all 50 images (highlighting the exact survivor IDs: `7/43`, `13/44`, `28/46`) across:
     - **Boundary 1**: clean inverted latent `z_hat_clean` (measure sign-error rate $p_j(a_j)$ binned by original written magnitude quantile and active-slot status).
     - **Boundary 2**: scrubbed latent `w_sm = sign(w_hat_clean) * |N(0,1)|` BEFORE generation (measure signed LLR alignment with true codeword `cw`, and run Polar decode directly on `w_sm`!).
     - **Boundary 3**: inverted regenerated PNG `z_hat_sm` after SD 2.1 I2P generation (verify exact image/latent identity, signed LLR alignment, CRC decode, and `Z1/Z2`).
     - **Isolated Oracle Control** (clearly labeled diagnostic-only, outside attack/confirmation): replace `sign(w_hat_clean)` with true written signs `sigma_written` + the EXACT same fresh `|N(0,1)|` magnitudes, proving whether `ECC` survival drops to `0/50` when sign errors are absent!
2. **Unified-Ledger Verification & `S_asym` across `Dist9` on `dev50`**:
   - Fix all Gate B runner bugs: (a) unconditional `Z1 < 5` veto on EVERY sign-layer hit (even when ECC passes); (b) single unified per-sample ledger recording BOTH `S_asym` and `S_sym` (resolving the 44 vs 45 discrepancy); (c) log per-image $\|z' - z\|^2 = 2\|z\|^2(1-\cos)$, exact Haar-LL leakage on all pairs vs PRC-noise pairs, full-word PRC recovery, and slot-list sync rate; (d) Single-Pass Registry keyed strictly by decoded index `i_hat`; (e) verify `test_fast_gf2.py`'s `uint64` Gauss-Jordan solver is 100% bit-exact vs `galois` across edge cases (rank deficiency, permuted rows, real inverted latents).
   - Re-evaluate `dev50` saved/regenerated `Dist9` & `Tripwire-5` under `S_asym` vs `S_sym` so we see true distortion performance before freezing.
3. **End-to-End Live 150/151-Step Imprint + `Tripwire-WM Appendix D (DINOv2 + SemBind_128)` Smoke on `dev50` subset (`N=20`: 10 COCO + 10 SDP)**:
   - Validates the exact `DINOv2 + SemBind_128` weighted LLR scorer (Eq. 3), `VAE100+DDIM50` vs `Plain DDIM50` verification, and exact 150-step (Tripwire paper) & 151-step (Müller code) Adam Imprint (Cross-COCO + Same-Prompt Sibling) on `adjswap_tail_1024_64`, `dct_tail_r24_2048_128`, `tripwire_full_sscd_128`, `tripwire_appD_dinov2_128`, and `farswap_tail_1024_64`.

### Stage C1: Frozen Calibration (`cal50`) + Core Decisive Confirmation (`confirm100`, 5 Independent Key Blocks, Resumable on `196` GPU 0)
- **Frozen Arms (8 arms, ordered by priority in resumable checkpoints)**:
  1. `adjswap_tail_1024_64` (**Primary Headline**: spatial `GS++`, native sampler, `SSCD + S_asym`, unconditional `Z1 < 5` veto)
  2. `dct_tail_r24_2048_128` (**Secondary Robustness Companion**: DCT `GS++`, native sampler, `SSCD + S_asym`, unconditional `Z1 < 5` veto)
  3. `tripwire_appD_dinov2_128` (**Official Tripwire-WM Appendix D Reproduction**: spatial `GS++`, full reflection, `DINOv2-giant + SemBind_128` first 128 bits, Eq. 3 weighted LLR scorer, Tripwire `T_orig < 2` ref test, evaluated with BOTH native **VAE100+DDIM50** AND **Plain DDIM50**!)
  4. `tripwire_full_sscd_128` (**Same-Hash Full-Reflection Control**: spatial `GS++`, full reflection, `SSCD + S_asym` + `S_sym`)
  5. `farswap_tail_1024_64` (**Matched-Energy Locality Causal Control**: spatial `GS++`, identical M=1024 & gap window, `SSCD + S_asym`)
  6. `dct_tail_r24_1024_64` (**Prespecified 64b Carrier/Payload Diagnostic**)
  7. `native_gspp_spatial` & `native_gspp_dct` (**Sign-Only Baselines + Single-Pass Registry Upper Bound** keyed by actual decoded `i_hat`; isolates DCT sign carrier gain from magnitude channel gain)
  8. Optional/Companion Channel-Hash Factorization arm: **`adjswap_tail_1024_128_dinov2` or `adjswap_tail_2048_128_dinov2`?** (See Q2 below!)
- **Frozen `confirm100` Evaluation Matrix (5 blocks × 20 prompts = 100 prompts, fresh secret key per block)**:
  - Clean (Plain DDIM50; plus VAE100+DDIM50 on `tripwire_appD_dinov2_128`, `adjswap_tail_1024_64`, `dct_tail_r24_2048_128`)
  - Distortions: Tripwire-5 (`jpeg70`, `blur3`, `noise001`, `resize05`, `bright2`) + 4 hard stress (`jpeg25`, `noise005`, `median7`, `erasing25`) + `vae_rt` + `regen_s06` (report Tripwire-5 and Dist9 separately!)
  - Live Forgeries (all `confirm100` sources):
    - **Live 150-step & 151-step Adam Imprint** (`lr=0.01`, differentiable 50-step DDIM, owner-matched SD 2.1 surrogate, final RGB output): **Cross-COCO** covers AND **Same-Prompt Sibling** covers (save both 150-step checkpoint and 151-step output in one pass = zero extra cost!).
    - **I2P Reprompt** with **SD 2.1 surrogate** AND **SD 1.5 surrogate**.
    - **Magnitude-Tamper Attacks** (`scrub_mag`, `scrub_q25`, `reflect05`) in each arm's native domain.

### Stage C2 & C3 (After Stage C1 Core Lock, on `196` GPU 0):
- **Stage C2**: Tripwire Table 5 White-Box & Transfer PGD (`eps = 2, 4, 8, 12/255`, `PC off/on`, disjoint clean PC calibration) on the 50 COCO `confirm100` sources, testing BOTH `S_asym` (continuous gradient!) and `S_sym` / `DINOv2+SemBind_128`.
- **Stage C3**: Disjoint `Null-2000` real COCO RGB audit (spatial + DCT blind `GS++` across keys), `SemBind` native baseline, and (if GPU window permits / after syncing SDXL) SDXL 1024² (`4,096 pairs / 64b`, GS threshold `16,815/32,768`) + FID/CLIP quality panel.

---

## 3. Five Specific Technical Questions for Your Round-3 Sign-Off

1. **Bit-Exactness Audit of `test_fast_gf2.py` (`gf2_row_reduce_and_solve_fast`)**:
   Please inspect `experiments/gateAB_blind_gspp_20261202/test_fast_gf2.py` vs `_boolean_row_reduce` + `np.linalg.solve` in `blind_gspp_channels.py` (lines 247-258 and 400-440). Is there ANY subtle difference in row selection order, rank-deficiency handling, or bit-packing when `k=68` (`n=8192`) that could cause even a `1/10,000` mismatch with `galois`? If there is any subtle difference (e.g., notice `test_fast_gf2.py` does full Gauss-Jordan eliminating ABOVE and BELOW pivot, whereas `_boolean_row_reduce` selects the pivot row from `j..n-1` — wait: does eliminating above `j` ever alter which row in `j+1..n-1` is picked as pivot?! Check carefully!).
2. **Fair, Zero-Handicap Calibration of `Tripwire-WM Appendix D (DINOv2 + SemBind_128)`**:
   - In Tripwire-WM Sec 3.5, bit-disagreement weights $p_j$ (`j=1..128`) are fitted on a held-out set, and threshold $\tau$ is set on calibration prompts (`94%` primary / `90%` secondary on `cal50`, PLUS should we also evaluate Tripwire's native `99.5%` on an auxiliary prompt-disjoint COCO set?).
   - If we fit $p_j$ on `cal50` (`N=50`), Laplace smoothing $(k_j+1)/(52)$ might under-weight ultra-stable bits vs fitting on 200–500 disjoint COCO captions from `coco2017/annotations_trainval2017.zip` (which is already on `196`!). Which is more rigorous and fair to Tripwire-WM: fitting $p_j$ on a disjoint 200-caption auxiliary COCO set (and then freezing $\tau$ on `cal50` for exact matched `94%`/`90%` TPR, plus checking `98-99.5%` on the auxiliary set), OR fitting both on `cal50`?
   - Also: how should we handle `DINOv2 + SemBind_128` on **Same-Prompt Sibling Imprint**? Should we ALSO add a small diagnostic ablation of `adjswap` + `DINOv2+SemBind_128` (or `Tripwire-Full` + `SSCD` already completes the 2×2 factorization with `AdjSwap` + `SSCD` and `Tripwire-Full` + `DINOv2+SemBind_128`)? Wait — look at the 2×2 matrix:
     - (Full-Reflect, DINOv2+SemBind128) = Official Tripwire-WM App D
     - (Full-Reflect, SSCD) = `tripwire_full_sscd_128`
     - (AdjSwap, SSCD) = Our Primary Headline (`adjswap_tail_1024_64`)
     - (AdjSwap, DINOv2+SemBind128) = wait: if we run `adjswap_tail_2048_128` with `DINOv2+SemBind128` (or evaluate BOTH hashes on `adjswap`? No, Pass-2 commits ONE hash!), would adding `adjswap_tail_2048_128_dinov2` make the 2×2 table bulletproof, or is 3 cells already enough?
3. **Keyed vs Public `Q_proj` (`512 -> 64/128`) across the 5 Confirmation Key Blocks**:
   - In `exp_gateAB_runner.py`, `Q_proj` was keyed by `k_prng`. In Gate C with 5 independent confirmation key blocks, should `Q_proj` be derived fresh per key block (matching the secret-keyed commitment model) while keeping a fixed `cal50` threshold $\tau$ (justified by orthogonal rotational invariance of random QR projections, which we can verify empirically across blocks), OR should `Q_proj` be a fixed public projection shared by `cal50` and `confirm100` (so `cal50` threshold transfers with zero projection variance and white-box PGD assumes `Q_proj` is public)?
4. **Stage C0 ScrubMag Trace & Unconditional `Z1 < 5` Calibration Cost**:
   - For the unconditional `Z1 < 5` veto on `adjswap_tail_1024_64` and `dct_tail_r24_2048_128`: on `dev50`, min genuine `Z1` across Clean/Dist9/Regen06 was `+9.0` to `+11.2`, while max ScrubMag/Reflect05 was `+2.9` to `+5.1`. Wait: notice `dct_tail_r24_2048_128` had `Reflect05 max Z1 = +5.1` (`1/16` slipped past `Z1 < 5` as `Unverified`!). Should we keep `Z1 < 5.0` frozen as prespecified in Round 2 (reporting the exact `cal50` genuine min `Z1` and alert cost), OR calibrate the `Z1` threshold on `cal50`?
5. **Runtime & Single-GPU (`196` GPU 0) Checkpoint Discipline**:
   - Any flaws in saving BOTH the **150-step** (Tripwire paper) and **151-step** (Müller code) Imprint outputs in a single Adam trajectory (`step 149` -> save 150-step RGB, run 1 more step -> save 151-step RGB)?
   - Any missing check in Stage C0 or Stage C1 before we begin running Stage C0 on `196` GPU 0?

Please inspect `test_fast_gf2.py` and `blind_gspp_channels.py` directly before answering Q1, and be blunt and concrete!
