# P1 COCO-1K Four-Arm Image Quality Panel Summary

- **Completion date (UTC+8)**: `2026-12-10 04:49:52` (wall clock `2h 48m 05s` across 2× RTX 3090, `0` OOM, `0` non-finite values)
- **Code revision**: `f21a41e2a7ff6cd1e953125615577bda49645cd7`
- **Panel protocol**: `N = 1,000` MS-COCO `val2017` prompts (`seed = 20261206`, `4,000` generated SD 2.1 Base 50-step images) evaluated against the full **`5,000` official MS-COCO `val2017` real photographs** (`FID-5K`, offline `pytorch-fid 0.3.0` Inception-v3 + local `CLIP ViT-L/14` + AlexNet `LPIPS 0.1.4` + `PSNR`).
- **Overlap hygiene**: `0` overlap with all Gate C/D generation, calibration, auxiliary, attack-cover, and confirmation cohorts and `0` exact `train2017` caption duplicates (`691` prompt IDs drawn from `gate_c_null2000` whose natural photos were never used for caption generation or threshold fitting).
- **Provenance digests**:
  - Frozen manifest SHA-256: `d23e21d3c01d7ca68a735efb6508e1cef42fcf1ecb7f60a24ede01a4238efeb4`
  - Full `val2017` real inventory SHA-256: `abe295e9f4b05ffb3b66be2e49d6e49f714508fbfbeb389080c36662568b0f12`
  - Remote summary `full/coco1k.json` SHA-256: `fa17e853eff3248a867711dd2e6b3ff7d27875b70466f153cf7ccbfc9bc8d933`

## 1. Distribution Quality & Paired Metrics vs. Unwatermarked SD 2.1 (`N = 1,000`)

| Arm | FID vs. COCO-5K ↓ | CLIP ViT-L/14 ↑ | LPIPS vs. Unwatermarked [95% CI] | PSNR vs. Unwatermarked, dB [95% CI] |
| :--- | ---: | ---: | :---: | :---: |
| `unwatermarked_sd21` | `55.9004` | `0.26549` | `0.00000 [0.00000, 0.00000]` | N/A (self-paired) |
| `bare_gspp` | `55.0852` | `0.26465` | `0.75387 [0.74903, 0.75852]` | `8.6815 [8.5853, 8.7821]` |
| **`dct_tail_r24_2048_128`** | **`55.3345`** | **`0.26442`** | `0.75039 [0.74581, 0.75522]` | `8.7402 [8.6452, 8.8392]` |
| `tripwire_appD_dinov2_128` | `54.8542` | `0.26565` | `0.75258 [0.74790, 0.75723]` | `8.7163 [8.6178, 8.8161]` |

## 2. Paired Metrics vs. Spatial `bare_gspp` (`N = 1,000`)

| Arm | LPIPS vs. Bare GS++ [95% CI] | PSNR vs. Bare GS++, dB [95% CI] |
| :--- | :---: | :---: |
| `unwatermarked_sd21` | `0.75387 [0.74903, 0.75852]` | `8.6815 [8.5853, 8.7821]` |
| `bare_gspp` | `0.00000 [0.00000, 0.00000]` | N/A (self-paired) |
| `dct_tail_r24_2048_128` | `0.75147 [0.74659, 0.75646]` | `8.6926 [8.5881, 8.7901]` |
| `tripwire_appD_dinov2_128` | `0.65663 [0.65079, 0.66255]` | `10.6003 [10.4942, 10.7140]` |

> **Interpretation note**: Paired intervals use 2,000 bootstrap draws over `(image_id, seed)`. Because `unwatermarked_sd21`, spatial `bare_gspp`, and DCT-domain `dct_tail_r24_2048_128` sample distinct latent realizations, distribution-level **FID vs. COCO-5K** and **CLIP ViT-L/14** are the primary image-quality metrics; `tripwire_appD_dinov2_128` shares spatial signs with `bare_gspp` (`LPIPS = 0.6566`), empirically confirming the full-reflection Pass-1→Pass-2 instance drift at `N = 1,000`.
