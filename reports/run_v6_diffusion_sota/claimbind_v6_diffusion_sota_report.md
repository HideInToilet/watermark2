# ClaimBind (`watermark2`) Real Generative Diffusion Local-Tamper & Official SOTA Head-to-Head Report

- **Generative Local Edits**: Real SD 2.1 Blended-Latent Diffusion (`DiffusionRecolor`: mean mask `19.1%`, mean LPIPS `0.104`; `DiffusionObjectSwap`: mean mask `22.6%`, mean LPIPS `0.1613`; exterior pixels 100% bit-identical).
- **Locked Threshold**: `rho_global_th = 0.4618` (strictly frozen from disjoint `cal32`).

## Part 1: ClaimBind vs Global-Only on Full `test64` Real Diffusion Local Edits

| Local Tamper Condition (`test64`) | **ClaimBind Full Pass ↓** (Caught ↑) | Global-Only Pass ↓ | Mean `rho_global` | Local Contradicted / Spatial |
| :--- | :---: | :---: | :---: | :---: |
| **RealisticRecolor** | **11/64 (17.2%)** (`82.8%` caught) | 64/64 (100.0%) | `0.7226` | 51/64 contra · 2/64 spatial |
| **DiffusionRecolor** | **41/64 (64.1%)** (`35.9%` caught) | 61/64 (95.3%) | `0.6843` | 18/64 contra · 1/64 spatial |
| **DiffusionObjectSwap** | **22/64 (34.4%)** (`65.6%` caught) | 57/64 (89.1%) | `0.5943` | 23/64 contra · 2/64 spatial |
| **ObjectRemoval** | **12/64 (18.8%)** (`81.2%` caught) | 39/64 (60.9%) | `0.5203` | 16/64 contra · 9/64 spatial |

## Part 2: Identical-Cohort `test32` Head-to-Head vs Official `SemBind (ICML 26)` & Official `SEAL (ICCV 25)`

| Condition (`test32`, identical SD 2.1 prompts) | **ClaimBind (Ours)** | Global-Only (Ablation) | Official SemBind (ICML 26, Full) | Official SEAL (ICCV 25) |
| :--- | :---: | :---: | :---: | :---: |
| **Clean** ↑ | **30/32 (93.8%)** | 32/32 (100.0%) | 28/32 (87.5%) | 32/32 (100.0%) |
| **RealisticRecolor** ↓ | **2/32 (6.2%)** | 32/32 (100.0%) | 26/32 (81.2%) | 30/32 (93.8%) |
| **DiffusionRecolor** ↓ | **21/32 (65.6%)** | 30/32 (93.8%) | 25/32 (78.1%) | 31/32 (96.9%) |
| **DiffusionObjectSwap** ↓ | **10/32 (31.2%)** | 27/32 (84.4%) | 7/32 (21.9%) | 19/32 (59.4%) |
| **ObjectRemoval** ↓ | **3/32 (9.4%)** | 18/32 (56.2%) | 7/32 (21.9%) | 15/32 (46.9%) |
