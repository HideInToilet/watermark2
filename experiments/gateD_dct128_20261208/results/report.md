# Gate D Confirm-128 & Stage D2 Audited Report

- **Unsealing & audit date (UTC+8)**: `2026-12-10` (`GPU2_ALL_DONE` at `04:39:07`, `GPU3_ALL_DONE` at `08:59:12`, CPU reconcile `AUDIT_PASSED`)
- **Preregistration**: [preregistration.json](../preregistration.json) (`manifest_sha256`: `10778ba656f22eac4921be21348fbe561c59e60818dd8bee83df0b957981ec98`)
- **Audited reconcile JSON**: [gateD_reconcile.json](gateD_reconcile.json)
- **Design**: `N = 128` disjoint MS-COCO `val2017` confirmation prompts across 8 independent confirmation key blocks (`8 × 16`), comparing `dct_tail_r24_2048_128` (`DCT-128`) vs `tripwire_appD_dinov2_128` (`AppD`), both with Purification Consistency (`PC`) enabled.

## 1. Preregistered Primary & Secondary Contrasts (`N = 128`)

- **Primary joint rule (`matched92`, 6 tests across `plain_ddim50` & `vae100_ddim50`)**: **`4 / 6` passed (`primary_pass = false`)**. Both sibling-Imprint superiority tests and both cross-Imprint noninferiority tests passed; both Clean noninferiority tests missed the `-5.0 pp` CI lower bound (`diff = -2.34 pp`, 95% CI `[-10.94, +5.49] pp`).
- **Secondary operating-point sensitivity (`cal64_94`, 6 tests across both tracks)**: **`6 / 6` passed**.

Both `plain_ddim50` and `vae100_ddim50` tracks yielded identical primary and secondary contrast counts:

| Operating Point | Endpoint | `DCT-128` | `AppD` | Diff (`DCT - AppD`) | Paired 95% CI | Block Sign `p` (8 blocks) | Preregistered Test |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| **`matched92` (primary)** | Clean | `110/128` (`85.9%`) | `113/128` (`88.3%`) | `-2.34 pp` | `[-10.94, +5.49]` | `1.0000` (`3+/3-/2=`) | **FAIL** (`lo < -5 pp`) |
| **`matched92` (primary)** | Sibling Imprint s150 | **`12/128` (`9.4%`)** | `109/128` (`85.2%`) | **`-75.78 pp`** | **`[-83.59, -67.97]`** | **`0.0078125`** (`8/8`) | **PASS** |
| **`matched92` (primary)** | Cross Imprint s150 | **`0/128` (`0.0%`)** | `1/128` (`0.8%`) | `-0.78 pp` | `[-2.34, +0.00]` | `1.0000` (`0+/1-/7=`) | **PASS** |
| **`cal64_94` (secondary)** | Clean | **`118/128` (`92.2%`)** | `114/128` (`89.1%`) | **`+3.13 pp`** | `[-3.91, +10.16]` | `1.0000` (`3+/3-/2=`) | **PASS** |
| **`cal64_94` (secondary)** | Sibling Imprint s150 | **`21/128` (`16.4%`)** | `113/128` (`88.3%`) | **`-71.88 pp`** | **`[-79.69, -64.04]`** | **`0.0078125`** (`8/8`) | **PASS** |
| **`cal64_94` (secondary)** | Cross Imprint s150 | **`0/128` (`0.0%`)** | `1/128` (`0.8%`) | `-0.78 pp` | `[-2.34, +0.00]` | `1.0000` (`0+/1-/7=`) | **PASS** |

## 2. Stage D2 White-Box Released-Target PGD & PC Audit (`N = 128`, `plain_ddim50`, `matched92`)

| Condition | `DCT-128` Pre-PC | `DCT-128` Post-PC | `DCT-128` PC Flags | `AppD` Pre-PC | `AppD` Post-PC | `AppD` PC Flags |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Genuine `clean` | `113/128` | `112/128` | `1/128` (`0.8%`) | `113/128` | `112/128` | `7/128` (`5.5%`) |
| Genuine `jpeg70` | `106/128` | `106/128` | `0/128` (`0.0%`) | `108/128` | `108/128` | `5/128` (`3.9%`) |
| Genuine `blur3` | `96/128` | `88/128` | `15/128` (`11.7%`) | `108/128` | `101/128` | `16/128` (`12.5%`) |
| PGD `2/255` | `75/128` | **`0/128`** | `128/128` | `10/128` | `1/128` | `111/128` |
| PGD `4/255` | `93/128` | **`0/128`** | `128/128` | `21/128` | `1/128` | `117/128` |
| PGD `8/255` | `89/128` | **`0/128`** | `128/128` | `26/128` | `1/128` | `122/128` |
| PGD `12/255` | `74/128` | **`0/128`** | `128/128` | `22/128` | `1/128` | `119/128` |

> **Scope boundary**: Stage D2 evaluates released-target feature-collision PGD followed by PC. PC-aware adaptive attacks (BPDA/EOT-PGD or latent-space joint optimization) are outside Gate D and remain required before claiming full-verifier adaptive security.

## 3. Secondary Post-PC Core & Sensitivity Conditions (`N = 128`, `plain_ddim50`)

| Condition | `DCT-128` (`matched92`) | `AppD` (`matched92`) | `DCT-128` (`cal64_94`) | `AppD` (`cal64_94`) |
| :--- | ---: | ---: | ---: | ---: |
| `jpeg70` | `104/128` (`81.3%`) | `106/128` (`82.8%`) | `113/128` (`88.3%`) | `109/128` (`85.2%`) |
| `jpeg25` | `76/128` (`59.4%`) | `87/128` (`68.0%`) | `82/128` (`64.1%`) | `88/128` (`68.8%`) |
| `blur3` | `89/128` (`69.5%`) | `101/128` (`78.9%`) | `92/128` (`71.9%`) | `103/128` (`80.5%`) |
| `noise001` | `112/128` (`87.5%`) | `112/128` (`87.5%`) | `119/128` (`93.0%`) | `112/128` (`87.5%`) |
| `noise005` | `79/128` (`61.7%`) | `91/128` (`71.1%`) | `82/128` (`64.1%`) | `93/128` (`72.7%`) |
| `median7` | `93/128` (`72.7%`) | `106/128` (`82.8%`) | `102/128` (`79.7%`) | `107/128` (`83.6%`) |
| `resize05` | `110/128` (`85.9%`) | `110/128` (`85.9%`) | `118/128` (`92.2%`) | `112/128` (`87.5%`) |
| `bright2` | `93/128` (`72.7%`) | `105/128` (`82.0%`) | `97/128` (`75.8%`) | `105/128` (`82.0%`) |
| `erasing25` | `91/128` (`71.1%`) | `106/128` (`82.8%`) | `102/128` (`79.7%`) | `109/128` (`85.2%`) |
| `vae_rt` | `111/128` (`86.7%`) | `113/128` (`88.3%`) | `119/128` (`93.0%`) | `115/128` (`89.8%`) |
| `regen_s06` | `106/128` (`82.8%`) | `112/128` (`87.5%`) | `111/128` (`86.7%`) | `112/128` (`87.5%`) |
| `reprompt_sd21` ↓ | `3/128` (`2.3%`) | `0/128` (`0.0%`) | `4/128` (`3.1%`) | `0/128` (`0.0%`) |
| `reprompt_sd15` ↓ | `5/128` (`3.9%`) | `0/128` (`0.0%`) | `8/128` (`6.3%`) | `1/128` (`0.8%`) |
| `scrub_mag` ↓ | `0/128` (`0.0%`) | `0/128` (`0.0%`) | `0/128` (`0.0%`) | `0/128` (`0.0%`) |
| `scrub_q25` ↓ | `0/128` (`0.0%`) | `0/128` (`0.0%`) | `0/128` (`0.0%`) | `0/128` (`0.0%`) |
| `reflect05` ↓ | `0/128` (`0.0%`) | `0/128` (`0.0%`) | `0/128` (`0.0%`) | `0/128` (`0.0%`) |
| `sibling_imprint_s151` ↓ | `12/128` (`9.4%`) | `112/128` (`87.5%`) | `21/128` (`16.4%`) | `115/128` (`89.8%`) |
| `cross_imprint_s151` ↓ | `0/128` (`0.0%`) | `1/128` (`0.8%`) | `0/128` (`0.0%`) | `1/128` (`0.8%`) |
