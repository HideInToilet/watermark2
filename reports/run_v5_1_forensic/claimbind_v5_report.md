# ClaimBind v5 (`watermark2`) Dual-Slot Color-Priority + Realistic Forensic SD 2.1 Report

- **Architecture**: `HybridClaimCarrier` (`r<18` frozen) + Dual-Slot Color-Priority Selector (`57/64` color coverage!) + Blur3-Stable Fixed-Point Commit (`avg_passes = 2.97`, KS median `p = 0.5012`)
- **Controls & Black-Box AUROC**: `COCO_Null = 0/64`, `UntouchedSibling = 0/64`, `Clean vs BlackBoxImprint AUROC = 1.0`, `Clean vs Reprompt AUROC = 0.9971`

| Condition | **ClaimBind v5 Full Pass** | Global-Only Pass (Ablation) | Local VLM Confirmed | Exact `L32` | Mean `rho_global` | Local Contradicted / Spatial |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean | **61/64 (95.3%)** | 64/64 (100.0%) | 61/64 | 64/64 (100.0%) | `0.7959` | 1/64 contra · 0/64 spatial |
| JPEG90 | **62/64 (96.9%)** | 64/64 (100.0%) | 62/64 | 64/64 (100.0%) | `0.7926` | 1/64 contra · 0/64 spatial |
| JPEG25 | **56/64 (87.5%)** | 63/64 (98.4%) | 56/64 | 60/64 (93.8%) | `0.783` | 2/64 contra · 0/64 spatial |
| Blur3 | **60/64 (93.8%)** | 64/64 (100.0%) | 60/64 | 64/64 (100.0%) | `0.7832` | 2/64 contra · 1/64 spatial |
| Resize0.75 | **61/64 (95.3%)** | 64/64 (100.0%) | 61/64 | 64/64 (100.0%) | `0.7953` | 1/64 contra · 0/64 spatial |
| ObjectRecolor | **15/64 (23.4%)** | 64/64 (100.0%) | 15/64 | 64/64 (100.0%) | `0.7174` | 43/64 contra · 1/64 spatial |
| RealisticRecolor | **11/64 (17.2%)** | 64/64 (100.0%) | 11/64 | 64/64 (100.0%) | `0.7226` | 51/64 contra · 2/64 spatial |
| ObjectRemoval | **12/64 (18.8%)** | 39/64 (60.9%) | 21/64 | 63/64 (98.4%) | `0.5203` | 16/64 contra · 9/64 spatial |
| BlackBoxImprint | **0/16 (0.0%)** | 0/16 (0.0%) | 9/16 | 16/16 (100.0%) | `0.1975` | 1/16 contra · 4/16 spatial |
| RepromptSD21 | **1/32 (3.1%)** | 1/32 (3.1%) | 10/32 | 32/32 (100.0%) | `0.1819` | 14/32 contra · 3/32 spatial |
