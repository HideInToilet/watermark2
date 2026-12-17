# ClaimBind v3 (`watermark2`) SD 2.1 Locked `cal32 -> test64` Final Report

- **Architecture**: Zero-Sign-Flip Co-Channel `HybridClaimCarrier` (`48-bit L32+CRC16` + Continuous Global Visual Anchor) + `4×4` Spatial Claims + `Grounding DINO + BLIP-2 + CLIP-L/14`
- **Geometry**: `cos_z = 0.9503`, `cos_low (r<14) = 1.0`, `energy = 1631.4`, `Draft→Release LPIPS = 0.3341`
- **Controls**: `COCO_Null FPR = 0/64`, `UntouchedSibling FPR = 0/64`
- **Clean vs Live 120-step ImprintStrong Global AUROC**: **`0.9909`** (cover LPIPS `0.0185`)

| Condition | **ClaimBind v3 Full Pass** | Global Pass | Local VLM Confirmed | Exact `L32` Readout | Mean `rho_global` | Local Contradicted / Spatial |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean | **53/64 (82.8%)** | 60/64 | 55/64 | 64/64 (100.0%) | `0.6167` | 5/64 contra · 3/64 spatial |
| JPEG90 | **54/64 (84.4%)** | 60/64 | 56/64 | 64/64 (100.0%) | `0.6162` | 3/64 contra · 3/64 spatial |
| JPEG25 | **53/64 (82.8%)** | 61/64 | 54/64 | 62/64 (96.9%) | `0.6132` | 2/64 contra · 4/64 spatial |
| Blur3 | **54/64 (84.4%)** | 61/64 | 55/64 | 64/64 (100.0%) | `0.6183` | 5/64 contra · 3/64 spatial |
| Resize0.75 | **54/64 (84.4%)** | 61/64 | 55/64 | 64/64 (100.0%) | `0.6186` | 4/64 contra · 3/64 spatial |
| ObjectRecolor | **16/64 (25.0%)** | 56/64 | 18/64 | 64/64 (100.0%) | `0.5431` | 36/64 contra · 3/64 spatial |
| ObjectRemoval | **10/64 (15.6%)** | 31/64 | 14/64 | 60/64 (93.8%) | `0.4042` | 24/64 contra · 10/64 spatial |
| ImprintStrong | **1/12 (8.3%)** | 1/12 | 9/12 | 12/12 (100.0%) | `0.2165` | 0/12 contra · 1/12 spatial |
