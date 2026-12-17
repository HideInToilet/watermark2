# ClaimBind v4 (`watermark2`) Fixed-Point Self-Consistent SD 2.1 Locked `cal32 -> test64` Report

- **Architecture**: Spectral-Shaped Low-Drift `HybridClaimCarrier` (`r<18` 100% frozen, `48-bit L32+CRC16` + Continuous `[SSCD; CLIP]` Anchor) + **Fixed-Point Self-Consistent Commit** (`avg_passes = 2.64`, re-commit on `61/96`, `Pass2→Pass3 LPIPS = 0.2677`)
- **Geometry & Normality**: `cos_z = 0.9566`, `cos_low (r<18) = 1.0`, `energy = 1422.7`, `Draft→Pass2 LPIPS = 0.2812`, `KS normality median p = 0.4712`
- **Controls**: `COCO_Null FPR = 0/64`, `UntouchedSibling FPR = 0/64`
- **Clean vs Live 120-step ImprintStrong Global AUROC**: **`0.9961`** (cover LPIPS `0.0185`)

| Condition | **ClaimBind v4 Full Pass** | Global Pass | Local VLM Confirmed | Exact `L32` Readout | Mean `rho_global` | Local Contradicted / Spatial |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean | **60/64 (93.8%)** | 62/64 | 61/64 | 64/64 (100.0%) | `0.7308` | 1/64 contra · 2/64 spatial |
| JPEG90 | **60/64 (93.8%)** | 62/64 | 61/64 | 64/64 (100.0%) | `0.727` | 1/64 contra · 2/64 spatial |
| JPEG25 | **59/64 (92.2%)** | 61/64 | 61/64 | 64/64 (100.0%) | `0.7106` | 1/64 contra · 2/64 spatial |
| Blur3 | **56/64 (87.5%)** | 62/64 | 57/64 | 64/64 (100.0%) | `0.7272` | 4/64 contra · 2/64 spatial |
| Resize0.75 | **57/64 (89.1%)** | 62/64 | 58/64 | 64/64 (100.0%) | `0.7319` | 3/64 contra · 2/64 spatial |
| ObjectRecolor | **17/64 (26.6%)** | 59/64 | 19/64 | 64/64 (100.0%) | `0.6463` | 40/64 contra · 2/64 spatial |
| ObjectRemoval | **6/64 (9.4%)** | 27/64 | 14/64 | 59/64 (92.2%) | `0.4579` | 23/64 contra · 8/64 spatial |
| ImprintStrong | **0/12 (0.0%)** | 0/12 | 9/12 | 12/12 (100.0%) | `0.1924` | 1/12 contra · 0/12 spatial |
