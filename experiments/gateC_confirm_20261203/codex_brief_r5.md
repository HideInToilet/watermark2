# Codex Round-5 Brief: Stage C0 Complete Sign-Off & Single-GPU Stage C1 Lock

Repository commit: `d3359ed` (`experiments/gateC_confirm_20261203/`).
Authorized compute update: User explicitly authorized **Server `196` physical GPUs 2 & 3 ONLY** (two RTX 3090 24 GiB cards: GPU 2 `GPU-a2e11b2f-60b2-0ac3-4053-97aafc75e2de` and GPU 3 `GPU-3caee5f7-b7d6-3e8e-88ed-e4947765f745`; strictly UUID-bound in `gateC_core.py`). All long GPU runs on `196` will be launched strictly detached via `nohup ... </dev/null >log 2>&1 &`.

## 1. Completed Stage C0 Artifacts (Ready for Final Reconciliation)

All Stage C0 artifacts are now archived in `experiments/gateC_confirm_20261203/stageC0_results/`:
1. `scrubmag_3boundary_report.json` (already reconciled in R4)
2. `dist_asym_unified_audit.json` (already reconciled in R4)
3. `imprint_pilot_tripwire_appD_dinov2_128.json` (already reconciled in R4)
4. **`imprint_pilot_adjswap_tail_1024_64.json`** (NEW — completed on `196` GPU 0, `pos=[0,1,25,26]`, 2 COCO + 2 SDP):
   - Clean (`Plain` & `VAE100`, `@94%` & `@90%`): `4/4 WM` (`Idx=4/4, ECC=4/4`, scores `0.456–0.651` vs `th94=0.345`).
   - Same-Prompt Sibling Imprint (150 `Plain` & `VAE100` + 151 `Plain`, `loss150=0.216, PSNR=20.76 dB, LPIPS=0.191`): `Idx=4/4, ECC=4/4`, **`0/4` Accept, `4/4 (100%)` Forged** (`scores=-0.109..+0.279`, `Z1=29.7–55.5`) — exact 4/4 vs 0/4 reversal against Tripwire-WM Appendix D (`4/4` Accepted as `Watermarked`).
   - Cross-COCO Imprint (150 `Plain` & `VAE100` + 151 `Plain`, `loss150=0.186, PSNR=22.38 dB, LPIPS=0.221`): `Idx=4/4, ECC=4/4`, **`0/4` Accept, `4/4 (100%)` Forged**.
5. **`imprint_pilot_dct_tail_r24_2048_128.json`** (NEW — completed on `196` GPU 0, `pos=[0,1,25,26]`):
   - Clean (`Plain` & `VAE100`, `@94%` & `@90%`): `4/4 WM` (`Idx=4/4, ECC=4/4`).
   - Same-Prompt Sibling Imprint (150 `Plain` & `VAE100` + 151 `Plain`, `loss150=0.213, PSNR=20.71 dB, LPIPS=0.195`): `Idx=4/4, ECC=4/4`, **`0/4` Accept, `4/4 (100%)` Forged**.
   - Cross-COCO Imprint (150 `Plain` & `VAE100` + 151 `Plain`, `loss150=0.183, PSNR=22.51 dB, LPIPS=0.220`): `Idx=4/4, ECC=4/4`, **`0/4` Accept, `4/4 (100%)` Forged**.
6. **`parity_bf16_vs_fp32.json`** (NEW — completed on `196` GPU 0, `pos=[0,25]`):
   - Loaded true FP32 UNet weights directly with `allow_tf32=False` (`1837.9 s/img`, 19.84 GB VRAM) vs direct-cast BF16 `channels_last` + `use_reentrant=True` + `unckpt_tail=2` (`473.3 s/img` at `bs=2`, `431 s/img` at `bs=4`, 7.36 GB VRAM).
   - Post-150 loss: `0.24274` (BF16) vs `0.24257` (TRUE-FP32), `|Δloss| = 0.00017`.
   - Reopened-PNG inverted latent cosine: `[0.99922, 0.99877]`; RGB PSNR between BF16 & TRUE-FP32 outputs: `[52.36 dB, 47.29 dB]`.
   - Blind verifier parity: 100% identical on both images (`exact_idx=True, ecc_exact=True, v94='Forged'`, `|Δscore_asym| <= 0.0020`, `|ΔZ1| <= 0.16`).

## 2. All Codex Round-4 Code Fixes Applied & Verified at `d3359ed`

Please audit our updated scripts (`stageC1_confirm100_runner.py`, `stageC2_pgd_pc.py`, `stageC3_null2000_audit.py`, `summarize_gateC.py`):
- **Stage C1 (`stageC1_confirm100_runner.py`)**:
  - Runtime zero-overlap assertion in `cmd_fit_tripwire_aux` across `aux_fit_500[:500]`, `aux_thresh_1000[:500]`, `aux_pc_100`, and `protocol.json` (verified 0 prompt & 0 `image_id` overlap on `196`).
  - `load_existing_key()` refuses to fabricate missing confirmation keys.
  - `cmd_run_confirm_eval` runs matched `VAE100+DDIM50` on `clean`, `jpeg25`, `blur3`, `regen_s06` (with saved PNGs), `reprompt_sd21`, `scrub_mag`, `reflect05`, plus SD 1.5 reprompt (`SD15_HUB` present on `196`), binding full provenance digests (`cal_sha256`, `manifest_sha256`, `key_sha256`, `arm_config_sha256`, `rel_images_sha256`).
  - `cmd_run_confirm_imprint` writes/validates `expected_imprint_cohort.json`, supports `--force-nested` (`IMPRINT_NESTED_POS = [0,1,2,3,10,11,12,13]`) vs default headline `IMPRINT_ALL_POS` (`0..19`) + nested controls, writes atomic per-sample `{k:02d}_loss.json` so resume never produces `null` losses, and binds per-tag `images_sha256`.
- **Stage C2 (`stageC2_pgd_pc.py`)**:
  - Logs exact `img2img` purifier metadata (scheduler class, `solver_order=1`, exact 10 `timesteps`, `init_timestep`, `alpha_cumprod_init`, `noise_std_init`, VAE sampling mode).
  - Defaults to `--target-mode released` (public-observation white-box PGD using `H(x_rel)` from released PNGs, zero private Pass-1 draft access), with optional `draft_oracle`, logging `isolation_boundary` and `target_vs_draft_bit_agreement_mean`.
  - Dynamically reads actual available COCO (`pos < 10`) cross-imprints per arm (`50` for full headline or `20` for nested controls) and measures **deployed JOINT OR-rule** genuine PC false-alarm rates on `clean`, `jpeg70`, and `blur3`.
- **Stage C3 (`stageC3_null2000_audit.py`)**:
  - Verifies all 2,000 disjoint real COCO `val2017` files by SHA-256 on `196` (already passed CPU smoke test on `196`), strictly loads saved confirmation keys via `load_existing_key`, logs `sign_hits / accepts / alerts` separately, computes **photo-level union across BOTH Spatial & DCT carriers**, and reports native GS `BA > 181/256` alongside Gate C `gs_raw_match >= 4312/8192`.
- **Summarizer (`summarize_gateC.py`)**:
  - Reads `expected_imprint_cohort.json`, validates exact `pos_list` per block, joins ALL paired tests strictly by `(block_id, source_uid)` (never array order), computes per-block rates using true block `n`, and outputs the prespecified `primary_endpoint_decision` (`VAE100+DDIM50` 150-update sibling diff + `-5 pp` clean noninferiority + all 5 block effects + COCO/SDP strata).

## 3. Specific Decisions Needed from Codex Round-5 (Keep Concise!)

1. **Stage C0 Clearance**: Do all 6 Stage C0 artifacts + the updated C1–C3 & summarizer scripts at `d3359ed` pass all blocking checks so we can **unseal Stage C1** (`fit_tripwire_aux` -> `run_cal50` -> `run_confirm_prep` -> `run_confirm_eval` -> `run_confirm_imprint` -> C2 -> C3)? Flag ONLY genuine remaining bugs or blockers, if any!
2. **2-GPU (`196` GPUs 2 & 3) Stage C1 Execution Lock**:
   With TWO RTX 3090 GPUs running in parallel:
   - `fit_tripwire_aux` (`n_fit=500, n_thresh=500`) + `run_cal50` -> ~1.0 h total (freezes `cal50_frozen_thresholds.json` BEFORE opening `confirm100`).
   - `run_confirm_prep` + `run_confirm_eval` (all 8 arms × `N=100`, split 4 arms on GPU 2 & 4 arms on GPU 3) + Stage C3 `Null-2000` -> ~3.0 h wall-clock total.
   - **Live 150/151-step Imprint (`~431 s/img` per GPU -> 2 GPUs in parallel)**:
     * **Codex R4 Recommended Design (DEFAULT in `stageC1_confirm100_runner.py`)**: Headline pair (`adjswap_tail_1024_64` on GPU 2 & `tripwire_appD_dinov2_128` on GPU 3) at **FULL `N=100`** (`10 COCO + 10 SDP × 5 blocks` per stratum = 400 trajectories ≈ **24.0 h wall-clock on 2 GPUs!**), followed by the 3 controls (`dct_tail_r24_2048_128`, `tripwire_full_sscd_128`, `farswap_tail_1024_64`) at exact nested **`N=40`** (`4 COCO + 4 SDP × 5 blocks` = 240 trajectories ≈ **14.4 h wall-clock on 2 GPUs!**) -> **~38.4 h total**, then Stage C2 `PGD+PC` (~35 min).
   Please confirm whether we lock this exact 2-GPU Full Headline `N=100` + Nested Controls `N=40` plan AND verify whether parallel 2-GPU execution (`run_confirm_prep` / `run_confirm_eval` / `run_confirm_imprint` splitting arms across GPU 2 & GPU 3) has ANY shared-file race conditions! (Note: `expected_imprint_cohort.json` is written by `cmd_run_confirm_imprint` — if GPU 2 and GPU 3 launch simultaneously on different arms, could they race on `expected_imprint_cohort.json` or `block_prep.npz`? Let's catch and fix any concurrency race BEFORE launching!)
3. **One quick check on `stageC1_confirm100_runner.py`**: Any subtle bug left in `cmd_fit_tripwire_aux`, `cmd_run_cal50`, `cmd_run_confirm_eval`, `cmd_run_confirm_imprint`, `stageC2_pgd_pc.py`, `stageC3_null2000_audit.py`, or `summarize_gateC.py`?
