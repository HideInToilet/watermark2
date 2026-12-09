# Gate E P2-A v2.1 with SDXL Base 1.0

The three arms are `sdxl_bare_gspp`, `sdxl_tripwire_appD`, and `sdxl_dct_tail_128` at 1024 × 1024. Each comparison pairs the caption, generation seed, source ID, and key block. The bare release supplies the Tripwire draft. The DCT arm uses its own carrier draft. The verifier computes the semantic query from the evaluated RGB image and recovers the payload blind.

| Component | Frozen setting |
| --- | --- |
| Sign layer | Four 128 × 128 latent channels, PRC/GS++ halves of 32,768 signs, minimum 16,815 raw matches, 128 repetitions of the 256 owner bits |
| DCT-Tail | Orthonormal 2D DCT-II, 8,192 active slots at radius ≥48, tail fraction 0.35, keyed magnitude reflection, Polar SCL8 and CRC24C |
| Content | First 128 DINOv2/SemBind bits with Appendix D weighted LLR, or the frozen Q128 SSCD projection with asymmetric cosine |
| Reference-field veto | DCT uses strictly `Z1_shell < 5` computed from untouched coordinates at radius ≥48 with every active slot excluded. `Z1_all` uses all untouched DCT coordinates as a diagnostic. Tripwire uses Gate C's all-coordinate signed midpoint correlation for the full-slot fallback and vetoes at `Z1_all < 5`. |
| Appendix D fit | 64 independent frozen SDXL draft/release pairs in `aux_appd_64`, with 128 fitted bit probabilities |
| PC fit | 100 native unwatermarked SDXL generations with independent frozen captions and seeds in `aux_pc_100`. Linear q99 Hamming and Q128 cosine drift cutoffs use the Stage C2 purifier, with strict comparison and the OR rule for SSCD. |
| Calibration | The 22nd eligible clean score per semantic arm sets the primary matched92 operating point, with inclusive ties. The 23rd supplies an optional secondary threshold. Bare GS++ retains its raw match threshold. |
| Null-200 | 200 disjoint natural COCO photos, each evaluated against four confirmation keys. Natural-photo PC drift has a separate report. Per-key and any-key FPR use photos as the denominator and an exact one-sided 95% upper bound. |
| Confirmation | Four independently keyed blocks of eight paired releases. Each source has an independent cover and Reprompt caption. |

A missing sign-layer detection yields `Unwatermarked`. A semantic arm with a reference veto yields `Forged` even when the CRC fails. A failed CRC with an intact reference yields `Unverified`. A recovered score and the PC gate distinguish `Watermarked` from `Forged`. The benign FFR is the number of final `Forged` verdicts divided by all scheduled examples in each benign condition, with failures and nonfinite results counted separately in the same denominator. Benign conditions are Clean, JPEG70, JPEG25, Blur3, Resize0.5, Erasing25, and Regen06.

Core adds live DDIM50 Reprompt and two ScrubMag conditions, for 10 conditions per arm. Full ScrubMag resamples magnitudes in the arm's native domain. Shell ScrubMag resamples only DCT magnitudes at radius ≥48 and preserves low frequencies and DCT signs before regeneration. Both render the modified inversion with the frozen source prompt and evaluate the resulting RGB image through the verifier. The audit gives each image's observed reference scores and veto, the number with defined reference scores, and the observed blocking rate over that denominator. Untested or undefined rates are JSON null.

Imprint uses the Adam updates from the pinned semantic-forgery commit `ca68950cd7b53b8438a49580f134b2a0db28d778`, adapted to SDXL with empty-prompt DDIM50. The source, cover, and verifier inversion share standard `[-1,1]` VAE inputs. Optional separate Imprint runs keep the 150- and 151-update snapshots for same-prompt and independent COCO covers. The 196 production pipeline ends after Core.

## Frozen queue and offline assets

`freeze` checks the pinned COCO captions and Gate C/D manifests, the complete COCO val2017 inventory, and normalized prompt, image ID, image SHA-256, caption similarity, and photo dHash exclusions. It uses a distinct high-range seed namespace and records exclusion counts in the queue. Freeze and verify the queue before allocating keys or collecting outcomes.

```text
python -B -m experiments.gateE_sdxl_dct128.run protocol
python -B -m experiments.gateE_sdxl_dct128.run freeze --val VAL_JSON --train TRAIN_JSON --images VAL2017 --gate-c GATE_C_MANIFEST --gate-c-protocol GATE_C_PROTOCOL --queue QUEUE_JSON
python -B -m experiments.gateE_sdxl_dct128.run preflight --queue QUEUE_JSON --queue-sha QUEUE_SHA --images VAL2017 --asset-lock ASSET_LOCK --asset-lock-sha ASSET_LOCK_SHA
```

The asset lock binds `model`, `revision`, `variant`, `assets`, and `versions`. Use Base 1.0 revision `462165984030d82259a11f4367a4eed129e94a7b` and variant `"fp16"` or null for safetensors. The assets are `sdxl`, `sscd`, `dino`, `masker`, `sembind_source`, and `projections`, each with an absolute path and SHA-256. The two directory assets also list the sorted relative files. A directory digest hashes the UTF-8 lines `<file SHA-256><two spaces><relative name>\n` in relative-path order. `versions` binds every distribution in `assets.DEPENDENCIES`. The pinned semantic-forgery checkout is resolved under `third_party/semantic-forgery`.

## GPU 0 smoke and Imprint benchmark

The runner uses the device UUIDs authorized by `tools/repo_policy/policy.py`. Linux hosts use `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and the matching physical UUID in `CUDA_VISIBLE_DEVICES`. Set the device independently for each single-GPU command. The profile requires an idle 24,000 MiB or larger GPU, 8 GiB of free project space, and a project-owned output directory. The Windows checks run offline with synthetic fixtures.

| Host | Authorized GPU indices | Output parent |
| --- | --- | --- |
| `196` | `0`, `1`, `2`, `3` | `/data/liyanlei/watermark2_exp/gateE_sdxl_dct128` |
| `249` | `5`, `7` | `/data0/liyanlei/watermark_research/gateE_sdxl_dct128` |

On 196 use only physical GPU 0 for the bf16 smoke and microbenchmarks. Each command takes the preflight queue, images, and lock arguments plus `--output SMOKE_ROOT --host 196 --gpu 0 --dtype bf16`.

- `run --smoke` uses two frozen smoke images, a separate key, and all three arms for Clean, both ScrubMag variants, and the two-update Imprint variants. `smoke_summary.json` records per-image reference vetoes, runtime, CUDA memory, and failure counts.
- Run `run --imprint-benchmark off` and `run --imprint-benchmark on` as separate processes against the same successful smoke root. Both reuse the first bare release and sibling cover. `imprint5-off.json` and `imprint5-on.json` bind their image digests and seeds and record peak allocated and reserved CUDA memory, setup time, mean Adam update time, and every loss. Both modes checkpoint the 50 outer inverse UNet calls.

## 196 GPU 0/1 pipeline and audit

Pass the same preflight arguments to `pipeline`, plus `--output /data/liyanlei/watermark2_exp/gateE_sdxl_dct128/runs/v2_1`, `--smoke-summary`, and `--smoke-summary-sha`. Bind the two workers individually to the physical GPU 0 and GPU 1 UUIDs on 196. The command requires a fresh output directory and a successful GPU 0 smoke bound to the same queue, lock, and code.

| Phase | GPU 0 | GPU 1 | Full-stage requirement |
| --- | --- | --- | --- |
| Auxiliary generation | 50 PC and 32 AppD pairs | 50 PC and 32 AppD pairs | Read every checkpoint and fit a single 128-bit weight vector |
| Clean calibration | 12 paired clean rows per arm | 12 paired clean rows per arm | Freeze matched92 after replaying all 24 rows per arm and all auxiliary rows |
| Null-200 | First 100 photos | Last 100 photos | Evaluate every photo against all four keys and audit all 200 |
| Core | Blocks 0–1 | Blocks 2–3 | Audit all 32 paired rows and 960 scheduled outcomes |

The run owns its output directory for all stages. Stage workers write disjoint rows and report their GPU and PID in `<stage>-gpu<slot>.json` and `<stage>-gpu<slot>.log`. `matched92.json` records the successful matched92 gate and the SHA-256 of `calibration.json`. `null200_summary.json` has per-arm FPR, failure accounting, and natural-photo PC drift. `gateE_core_summary.json` binds the run and calibration digests and contains `null200`, `confirm_core`, and `confirm_imprint` (marked `NOT_REQUESTED`). Core reports per-arm and per-block denominators, four-state counts before and after PC, benign FFR, per-image reference metrics, and paired comparisons. The key-block bootstrap 95% interval and sample-level exact McNemar test are primary. The exact four-block sign test is descriptive, with minimum two-sided p = 0.125.

The final verifier writes one of `GATE_E_CORE_DONE` or `GATE_E_CORE_FAILED`. The success marker binds the audited summary digest. The failure marker records the stage and error. `audit --phase confirm-core` independently replays the required checkpoints from `--queue`, `--queue-sha`, `--output`, `--run-sha`, and `--calibration-sha`. For independent single-GPU work, `run --phase calibrate` freezes a complete calibration, `run --phase null` accepts the calibration digest, and `run --phase confirm-core --block B` accepts both the calibration and the chosen block. Separate Imprint runs use `--phase confirm-imprint`, `--imprint-per-block`, and `--imprint-inner-ckpt`.
