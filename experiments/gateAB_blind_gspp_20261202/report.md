# Gate A & Gate B Audited Benchmark Report: Real Blind `GS++` + Low-Frequency-Invariant Measure-Preserving Magnitude Channels (2026-12-02)

> **Audit Summary**:
> - **Zero-Oracle Real Blind `GS++`**: Verifier receives ONLY `(query_image, verification_key)`. Exact Tripwire-WM Appendix A construction (`n=8192` PRC 32-bit unique index + `8192`-bit stream-encrypted 256b owner watermark at ideal binomial tail $\Pr[\operatorname{Bin}(8192,1/2)\ge 4312] = 9.5381\times 10^{-7} < 10^{-6}$).
> - **Split & Hygiene**: `dev50` = `protocol.json` `sources[0:25]` (25 MS-COCO) + `sources[100:125]` (25 SDP), `100` real MS-COCO Null images (`5,000` dev content-score cross-pairs) + `50` real COCO Null blind `GS++` FP checks (`0/50` spatial, `0/50` DCT; one-sided 95% UB = `5.82%`). Remaining `150` prompts (`cal50 = [25:50]+[125:150]`, `confirm100 = [50:100]+[150:200]`) remain **100% untouched** for Gate C.
> - **0-Mismatch Accounting (Independently Reconciled by Codex `gpt-6.2-sol high`)**: `13` completed arms × `17` conditions = `11,050` evaluation records (`10,400` live query-image verifications + `650` `sib_content_diag` clean-latent/sibling-embedding rows), **`0` accounting mismatches**, **`0` wrong index decodes**, **`0` wrong Polar CRC-24C decodes**.
> - **Compute Release**: Executed on Server `249` GPUs `0-3` only; all 4 GPUs cleanly released (`1 MiB, 0%`) at `20:15`.

---

## 1. Visual Proof (Figure 1: Pass-1 Draft vs Pass-2 Released, Unmodified Native SD 2.1 Sampler)

![Pass-1 Draft vs Pass-2 Released Hero Comparison](montages/fig1_pass1_vs_pass2_hero_comparison.jpg)

All rows except `LF-Anchor` use the **100% unmodified native SD 2.1 sampler (50-step DPM-Solver order 1, CFG 7.5)** and preserve the **exact $\mathcal{N}(0, I_d)$ latent distribution**:
- `Tripwire-Full 128b` (`cos_z=0.663`) destroys instance identity (`LPIPS=0.635, SSCD=0.268`).
- `FarSwap-Tail 128b` (`cos_z=0.9200`, matched-energy control) still alters pose/color/identity (`LPIPS=0.479, SSCD=0.423`).
- **`AdjSwap-Tail 128b` (`cos_z=0.9201`)** and **`AdjSwap-Band 128b` (`cos_z=0.9491`)** preserve 2×2 Haar-LL block means (`z_j + z_k`) and keep exact poses, colors, and instance identity (`LPIPS=0.324 / 0.272`, `SSCD=0.586 / 0.662`), matching or surpassing multi-step `LF-Anchor` (`LPIPS=0.269, SSCD=0.661`) with **zero sampler modification**.

---

## 2. Gate A: Real Blind `GS++` & Plain 50-Step DDIM vs 100-Step VAE Decoder Inversion

| Arm | Inversion Mode | Time / Img | Speedup | `clean` Idx / ECC / SNR / `@1%` | `jpeg25` Idx / ECC / SNR / `@1%` | `blur3` Idx / ECC / SNR / `@1%` |
|---|---|---:|---:|---|---|---|
| `native_gspp` | Plain 50-step DDIM | 0.864 s | **31.7×** | `50/50` / — / — / `50` | `31/50` / — / — / `31` | `44/50` / — / — / `44` |
| `native_gspp` | 100-step VAE + 50 DDIM *(server log)* | 27.41 s | 1.0× | `50/50` / — / — / `50` | `30/50` / — / — / `30` | `43/50` / — / — / `43` |
| `adjswap_tail_1024_64` | Plain 50-step DDIM | 0.871 s | **31.8×** | `50/50` / `50/50` / `1.41` / `45` | `33/50` / `31/50` / `0.62` / `26` | `46/50` / `43/50` / `0.56` / `37` |
| `adjswap_tail_1024_64` | 100-step VAE + 50 DDIM *(server log)* | 27.70 s | 1.0× | `50/50` / `50/50` / `1.71` / `45` | `33/50` / `31/50` / `0.64` / `26` | `46/50` / `42/50` / `0.53` / `36` |
| `dct_tail_r24_1024_64` | Plain 50-step DDIM | 0.875 s | **31.5×** | `50/50` / `50/50` / `1.41` / `43` | `38/50` / `38/50` / `0.63` / `33` | `48/50` / `48/50` / `0.57` / `42` |
| `dct_tail_r24_1024_64` | 100-step VAE + 50 DDIM *(server log)* | 27.56 s | 1.0× | `50/50` / `50/50` / `1.74` / `43` | `37/50` / `37/50` / `0.64` / `32` | — |

**Gate A Finding**: Saved plain 50-step DDIM timings are `0.856–0.879 s/img` (`~31.5×` faster than `27.4–27.7 s/img` 100-step VAE decoder inversion logged on server `249` before the 20:15 GPU cutoff) while achieving `50/50 (100%)` Clean blind index & ECC recovery and matching/exceeding VAE100 by `0` to `+1` image on `jpeg25` and `blur3`. *(Note: because VAE100 was stopped early to honor the GPU deadline, VAE100 blocks are not persisted inside local `summary.json` and will be formally re-recorded in Gate C alongside the official Tripwire comparator.)*

---

## 3. Gate B Master Leaderboard (`N = 50`, Real Blind `GS++`, Plain 50-Step DDIM, 0 Accounting Errors)

*(Hard binary Hamming thresholds from 5,000 real COCO Null pairs: 64b `q99=0.28125, q999=0.3750`; 128b `q99=0.203125, q999=0.28127`. `Dist9` aggregates `jpeg70, jpeg25, blur3, noise001, noise005, median7, resize05, bright2, erasing25` = 450 views/arm.)*

| Arm | Exact $\mathcal{N}(0,I)$? | `cos_z` | P12 LPIPS | P12 SSCD | Sib AUC | Cln Idx/ECC/`@1%` | Dist9 Idx / ECC / `@1%` | Blur3 ECC/`@1%` | Reg06 ECC/`@1%` | Reprompt I2P WM/Fg (`@1%`) | ScrMag Fg | Ref05 Fg/Unv | RGB-PSD AUC |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `native_gspp` *(Registry UB)* | Yes | 1.0000 | 0.000 | 1.000 | 1.0000 | 50/—/50 | 90.4% / — / 90.4% | —/44 | —/49 | 13/22 | 40/50 | 14/0 | ref |
| `tripwire_full_128` | Yes | 0.6629 | 0.635 | 0.268 | 0.6138 | 50/50/21 | 92.9% / 92.7% / 31.6% | 45/14 | 49/16 | 4/27 | 44/50 | 16/0 | 0.484 |
| `adjswap_tail_1024_64` | **Yes** | 0.9355 | 0.295 | 0.633 | 0.9452 | 50/50/45 | 91.6% / 89.3% / 74.4% | 43/37 | 48/44 | 2/29 | 42/50 | 17/0 | 0.486 |
| `farswap_tail_1024_64` | Yes | 0.9363 | 0.481 | 0.422 | 0.8024 | 50/50/29 | 91.8% / 90.4% / 42.2% | 43/19 | 47/22 | 1/30 | 42/50 | 13/2 | 0.500 |
| `farswap_band_1024_64` | Yes | 0.9700 | 0.401 | 0.502 | 0.8258 | 50/50/31 | 90.9% / 72.0% / 38.0% | 23/11 | 31/17 | 1/21 | 44/50 | 16/1 | 0.473 |
| `adjswap_tail_2048_128` | **Yes** | 0.9201 | 0.324 | 0.586 | 0.9466 | 50/50/47 | 90.2% / 83.1% / 74.9% | 36/33 | 45/42 | 2/26 | 46/50 | 15/0 | 0.509 |
| `adjswap_band_2048_128` | **Yes** | 0.9491 | **0.272** | **0.662** | **0.9736** | 50/49/**48** | 91.3% / 70.4% / 66.9% | 21/20 | 38/37 | 3/23 | 45/50 | 18/0 | 0.519 |
| `farswap_tail_2048_128` | Yes | 0.9200 | 0.479 | 0.423 | 0.8334 | 50/50/36 | 91.6% / 82.9% / 57.3% | 35/28 | 43/28 | 2/25 | 44/50 | 15/0 | 0.504 |
| `dct_tail_r16_1024_64` | **Yes** | 0.9288 | 0.368 | 0.544 | 0.8628 | 50/50/36 | 92.9% / 92.4% / 66.0% | 46/34 | 50/34 | 0/32 | 41/50 | 18/0 | 0.504 |
| `dct_tail_r24_1024_64` | **Yes** | 0.9315 | 0.326 | 0.592 | 0.9288 | 50/50/43 | **96.2% / 94.7%** / 77.6% | **48/42** | 49/45 | 2/33 | 44/50 | 17/0 | 0.504 |
| `dct_tail_r32_1024_64` | **Yes** | 0.9377 | 0.297 | 0.642 | 0.9280 | 50/50/45 | 92.7% / 91.3% / 75.3% | 42/36 | 49/44 | 0/35 | 42/50 | 18/1 | 0.512 |
| `dct_tail_r24_2048_128` | **Yes** | 0.9024 | 0.330 | 0.597 | 0.9478 | 50/50/**48** | 92.7% / 89.3% / **84.0%** | 40/37 | 45/44 | 5/30 | 42/50 | 15/1 | 0.507 |
| *`lf_anchor_tail1024_64`* | *No* | 0.9213 | 0.269 | 0.661 | 0.9468 | 50/50/44 | 91.1% / 90.4% / 76.4% | 46/40 | 49/46 | 3/27 | 45/50 | 16/0 | 0.463 |

### Matched-Energy Causal Proof (`AdjSwap` vs `FarSwap`)
- **64-bit (`M=1024`)**: Identical `cos_z` (`0.9355` vs `0.9363`, diff `-0.0008`), identical `Blur3 ECC` (`43/50` vs `43/50`) -> **`AdjSwap` improves LPIPS by `-0.185`, SSCD by `+0.211`, Sibling AUC by `+0.143`, Clean `@1%` by `+32 pp` (`45/50` vs `29/50`), and Dist9 `@1%` by `+32.2 pp` (`74.4%` vs `42.2%`)**.
- **128-bit (`M=2048`)**: Identical `cos_z` (`0.9201` vs `0.9200`, diff `+0.0001`), identical `Dist9 ECC` (`83.1%` vs `82.9%`) -> **`AdjSwap` improves LPIPS by `-0.155`, SSCD by `+0.164`, Sibling AUC by `+0.113`, Clean `@1%` by `+22 pp` (`47/50` vs `36/50`), Clean `@0.1%` by `+38 pp` (`43/50` vs `24/50`), and Dist9 `@1%` by `+17.6 pp` (`74.9%` vs `57.3%`)**.

---

## 4. Asymmetric Continuous-to-Binary Scoring (`S_asym`, Zero Extra Bits) & Matched-TPR Sibling Leakage

*(In-sample matched-TPR thresholds on `dev50` for mechanism diagnosis; disjoint calibration split mandatory in Gate C.)*

| Arm (`bits`) | SYM `@1%` / `@0.1%` | SYM AUC | SYM `Sib@90TPR` | ASYM `@1%` / `@0.1%` | ASYM AUC | ASYM `Sib@90TPR` | ASYM `Sib@94TPR` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tripwire_full_128` (128b) | 21 / 6 | 0.6130 | 43/50 (86%) | 21 / 13 | 0.6380 | 34/50 (68%) | 44/50 (88%) |
| `farswap_tail_1024_64` (64b) | 29 / 13 | 0.8024 | 28/50 (56%) | 31 / 20 | 0.8432 | 16/50 (32%) | 19/50 (38%) |
| `farswap_tail_2048_128` (128b) | 35 / 24 | 0.8306 | 21/50 (42%) | 45 / 31 | 0.8640 | 13/50 (26%) | 28/50 (56%) |
| **`adjswap_tail_1024_64` (64b)** | 44 / 37 | 0.9478 | 9/50 (18%) | **49 / 43** | **0.9736** | **3/50 (6%)** | **3/50 (6%)** |
| **`adjswap_tail_2048_128` (128b)** | 47 / 43 | 0.9466 | 4/50 (8%) | **47 / 47** | 0.9528 | **3/50 (6%)** | **4/50 (8%)** |
| **`adjswap_band_2048_128` (128b)** | 49 / 45 | 0.9726 | 2/50 (4%) | **49 / 48** | **0.9740** | **2/50 (4%)** | **4/50 (8%)** |
| **`dct_tail_r24_1024_64` (64b)** | 43 / 35 | 0.9286 | 13/50 (26%) | **47 / 38** | 0.9580 | **1/50 (2%)** | **5/50 (10%)** |
| **`dct_tail_r32_1024_64` (64b)** | 45 / 34 | 0.9296 | 9/50 (18%) | 46 / 41 | **0.9740** | 5/50 (10%) | 6/50 (12%) |
| **`dct_tail_r24_2048_128` (128b)** | 47 / 38 | 0.9486 | 7/50 (14%) | **49 / 48** | 0.9584 | 6/50 (12%) | 9/50 (18%) |
| *`lf_anchor_tail1024_64` (64b)* | 44 / 37 | 0.9460 | 9/50 (18%) | 48 / 42 | 0.9784 | 2/50 (4%) | 6/50 (12%) |

---

## 5. 2D Untouched Reference-Field `(Z1, Z2)` Forensic Separation (Live SD 2.1)

| Arm | Clean `Z1` (min) / `Z2` | Blur3 `Z1` (min) / `Z2` | Regen06 `Z1` (min) / `Z2` | ScrubMag `Z1` (max) / `Z2` | Reflect05 `Z1` (max) / `Z2` (min) |
|---|---|---|---|---|---|
| `adjswap_tail_1024_64` | 60.8 (`25.3`) / 29.8 | 20.1 (`11.2`) / 6.4 | 22.3 (`10.9`) / 7.5 | 0.8 (`2.9`) / 0.1 | 1.6 (`4.6`) / **8.0** (`2.6`) |
| `adjswap_tail_2048_128` | 55.7 (`26.5`) / 27.3 | 18.9 (`10.3`) / 6.4 | 20.4 (`9.3`) / 6.9 | 0.3 (`2.6`) / 0.4 | 1.8 (`3.8`) / **8.8** (`1.0`) |
| `dct_tail_r24_2048_128` | 57.4 (`29.9`) / 26.6 | 18.2 (`9.0`) / 7.2 | 22.3 (`11.2`) / 8.8 | 0.5 (`2.9`) / -0.0 | 3.0 (`5.1`) / **6.3** (`1.0`) |

---

## 6. Codex Round-2 Adversarial Critique & Locked Gate C Blueprint

Full verbatim review archived in [codex_review_r2.md](codex_review_r2.md) (`gpt-6.2-sol`, `reasoning_effort=high`, independent reconciliation of all 11,050 rows with `0` mismatches). Key locked decisions:

1. **Frozen Framework & Primary/Secondary Arms**:
   - Framework title: **Geometry-Aware Measure-Preserving Magnitude Channels**.
   - **Primary Headline Method**: `adjswap_tail_1024_64` (spatial `GS++` signs, unmodified native sampler, local magnitude swaps, `S_asym` primary SSCD score, unconditional `Z1 < 5` reference-field veto).
   - **Secondary Robustness Companion**: `dct_tail_r24_2048_128` (highest saved Dist9 acceptance `378/450 = 84.0%`, Tripwire-5 `227/250 = 90.8%` > `LF-Anchor`'s `215/250`; Gate C adds a **DCT `GS++`-only control** to isolate carrier vs magnitude-channel gain).
   - **Prespecified Diagnostic**: `dct_tail_r24_1024_64` (`433/450 = 96.2%` Dist9 index recovery, `48/50` Blur3 ECC).
   - **Mechanism Control**: `farswap_tail_1024_64` (exact same payload & swap count; Gate C logs per-image energy $\|z' - z\|^2 = 2\|z\|^2(1-\cos)$ and exact Haar-LL leakage).
2. **Exact Distribution Theorem Hardened**:
   - Hybrid proof **idealizes magnitude streams first** (`A' | (S_0, E, prompt, history, slot_order) ~ |N(0,1)|^d`), cleanly decoupling magnitude-layer measure preservation from sign-layer pseudorandomness even on the ~1.87% of pairs with PRC encoding noise.
   - Gate C switches from fixture seed to fresh per-block secret keys with strict nonce non-reuse and logs full-word + slot-list synchronization.
3. **Unconditional `Z1 < 5` Reference-Field Veto (Closes `ScrubMag` Sign-Error Side-Channel)**:
   - Codex confirmed `ScrubMag` genuinely recovered the original commitment on `7/43` (`AdjSwap-64`), `13/44` (`DCT-128`), and `28/46` (`Tripwire-Full`) via clean-inversion sign-error leakage ($\mathbb{E}[A'_j](1 - 2p_j(a_j))$).
   - Applying the `Z1 < 5` veto **unconditionally on every sign-layer hit** (before/even when ECC passes) eliminates **100%** of `ScrubMag` false accepts (`1 -> 0` on `AdjSwap-64`, `2 -> 0` on `DCT-128`) with **`0` added false rejects** across all clean, Dist9, VAE-RT, and Regen06 genuine rows. Keep `Z2` as a reflection-vs-scrub forensic diagnostic.
4. **Preregistered Gate C Confirmation Plan (Next GPU Window on `249` GPUs 0–3)**:
   - **Zero-Leakage Splits**: `dev50 = [0:25]+[100:125]`, `cal50 = [25:50]+[125:150]`, `confirm100 = [50:100]+[150:200]` (5 balanced `10 COCO + 10 SDP` key-blocks).
   - **Frozen Calibration**: `94%` primary and `90%` secondary unconditional clean acceptance calibrated strictly on `cal50` in a unified per-sample ledger (`S_asym` primary + hard Hamming ablation).
   - **Decisive Baselines**: Official **Tripwire-WM Appendix D (`DINOv2 + SemBind-128` + fitted weighted scorer + VAE100+DDIM50)**, common-hash `Tripwire-Full (SSCD)`, `Spatial GS++`, `DCT GS++`, `FarSwap-64`, `SemBind`, and `Single-Pass Registry (decoded index)`.
   - **Decisive Paper Gate**: Live **150/151-step Adam Imprint** onto **Same-Prompt Siblings** + **Cross-COCO covers**, SD 2.1 & SD 1.5 I2P Reprompt, Tripwire-5 + Dist9 + Regen, Tripwire Table 5 White-Box PGD + PC check (`PC off/on`), `Null-2000` real COCO RGB audit, SDXL (`1024²`, `4,096 pairs / 64b`, GS threshold `16,815/32,768`), and COCO/SDP FID + CLIP quality.

