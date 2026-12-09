# Gate E P2-A v2 with SDXL Base 1.0

The protocol compares `sdxl_bare_gspp`, `sdxl_tripwire_appD`, and `sdxl_dct_tail_128` at 1024 × 1024. Every three-arm comparison shares a caption, generation seed, source ID, and key block. The spatial bare release supplies the Tripwire draft. The DCT arm uses its own DCT-carrier draft and the same caption and seed. The detector derives its semantic query from the evaluated RGB image and recovers the embedded payload blind.

## Frozen design

| Component | Setting |
| --- | --- |
| Sign layer | `(4, 128, 128)` latent, PRC/GS++ halves of 32,768 signs, minimum 16,815 raw matches, 128 repetitions of the 256 owner bits |
| DCT-Tail | Orthonormal 2D DCT-II, 8,192 slots at radius ≥48, tail fraction 0.35, keyed magnitude reflection and Polar SCL8/CRC24C |
| Content | Released DINOv2/SemBind first 128 bits with Appendix D weighted LLR, or the frozen Q128 SSCD projection with asymmetric cosine |
| Calibration | `cal24` sets the primary `matched92` threshold at the 22nd eligible clean score per semantic arm (22/24, or 91.7%), with inclusive ties. The 23rd eligible score supplies an optional secondary threshold when available. The bare arm retains the raw GS++ threshold. |
| PC | `aux_pc_100` contains 100 natural COCO images for linear q99 Hamming drift and Q128 SSCD cosine drift cutoffs. Apply the OR rule to SSCD. |
| Appendix D weights | `aux_appd_24` supplies 24 paired SDXL draft and release hashes for the bit weights. |
| Confirmation | `confirm32` contains four independently keyed blocks of eight. Each source gets one independent cross cover and one independent Reprompt target. Report paired differences by key block, a block bootstrap interval, and the exact block sign test. |
| Null-200 | 200 disjoint real COCO photos, evaluated against all four confirmation keys. Report per-key and any-key FPR with an exact one-sided 95% upper bound over photographs. |
| Conditions | Clean, JPEG70, JPEG25, Blur3, Resize0.5, Erasing25, Regen06, live DDIM50 Reprompt, and live Imprint after 150 and 151 Adam updates on same-prompt siblings and independent Cross-COCO covers |

Commit `ca68950cd7b53b8438a49580f134b2a0db28d778` pins the semantic-forgery baseline. Imprint executes the released Adam loop update with SDXL VAE and empty-prompt DDIM50 adapters. The reference uses the released `[0,1]` entry range and the cover uses `[-1,1]`. Reprompt follows the repository's published-method adapter with one live candidate using disjoint COCO target captions. It evaluates the Reprompt method on SDXL with COCO targets, with the original I2P prompt benchmark outside this design. Regen06 and the RGB transformations use the existing Gate C controls. PC reuses the Stage C2 purifier schedule and drift functions on SDXL. It uses 10 denoising updates from the 200-step, strength-0.05 solver grid.

`protocol` prints the design digest. `freeze` takes the four Gate D-pinned COCO and Gate C inputs plus the complete COCO `val2017` JPEG inventory. It excludes normalized train-caption matches, Gate C and D IDs, exact image hashes, and normalized prompt matches. The selection also excludes caption-bigram Jaccard similarity ≥0.8 and photo dHash distance ≤4 against available excluded `val2017` identities and frozen Gate D hashes. It assigns paired seeds, cover and Reprompt identities in deterministic order and stops before publishing if any split is short. Record the frozen queue digest before allocating keys or collecting any outcome.

```text
python -B -m experiments.gateE_sdxl_dct128.run protocol
python -B -m experiments.gateE_sdxl_dct128.run freeze --val VAL_JSON --train TRAIN_JSON --images VAL2017 --gate-c GATE_C_MANIFEST --gate-c-protocol GATE_C_PROTOCOL --queue QUEUE_JSON
python -B -m experiments.gateE_sdxl_dct128.run preflight --queue QUEUE_JSON --queue-sha QUEUE_SHA --images VAL2017 --asset-lock ASSET_LOCK --asset-lock-sha ASSET_LOCK_SHA
```

## Offline runtime and review

The offline asset lock contains `model`, `revision`, `variant`, `assets`, and `versions`. Use the Base 1.0 revision `462165984030d82259a11f4367a4eed129e94a7b`, with `variant` set to `"fp16"` or `null` for safetensors. Specify `sdxl`, `sscd`, `dino`, `masker`, `sembind_source`, and `projections` under `assets`, each with an absolute `path` and a verified `sha256`. The `sdxl` and `dino` directory entries also require sorted relative `files`. Their digest is over UTF-8 lines in the form `<file SHA-256><two spaces><relative name>\n`, in relative-path order. `versions` binds every distribution named in `assets.DEPENDENCIES` to its installed version. Supply the reviewed lock digest separately. The pinned semantic-forgery checkout must be present under `third_party/semantic-forgery`.

The `run` subcommand takes the same queue, image, and asset arguments as `preflight`, plus `--output`, `--host`, `--gpu`, and `--dtype bf16` or `--dtype fp16`. The default host is `249`. The runner checks the host and GPU against `tools/repo_policy/policy.py` before querying the device or opening the output directory.

| Host | Authorized `--gpu` | Output parent |
| --- | --- | --- |
| `196` | `2` or `3` | `/data/liyanlei/watermark2_exp/gateE_sdxl_dct128` |
| `249` | `5` or `7` | `/data0/liyanlei/watermark_research/gateE_sdxl_dct128` |

Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `CUDA_VISIBLE_DEVICES` to the authorized physical GPU UUID from the policy. The runner requires an idle GPU with at least 24,000 MiB of device memory and 8 GiB of free project disk space. Use a dedicated child directory for each run. The profile uses batch size one, a sliced and tiled VAE, float32 standalone VAE encode/decode, gradient-checkpointed Imprint, and CPU transfers between model stages.

- `--smoke` uses two separate smoke sources, a separate key, all three arms, complete DDIM50 inversions and two Imprint updates on each cover stratum. The JSON report distinguishes observed time, peak CUDA memory, finite outcomes and retained bytes from the approximate full-panel estimates.
- `--phase calibrate` publishes an immutable calibration artifact and prints its SHA-256. Confirmation and `--phase null` take that digest via `--calibration-sha`. Use `--block 0` through `--block 3` to submit individual confirmation blocks.
- `--phase confirm-core` runs Clean, the five RGB distortions, Regen06 and live DDIM50 Reprompt on all 32 images. `--phase confirm-imprint` runs the paired Imprint conditions on the first `--imprint-per-block` images in each frozen block. Valid values are 1 through 8, with 8 as the default. Values 2 and 3 select 8 and 12 images respectively. `--phase confirm` runs both phases for all 32 images.
- Either phase can start first. The phases share release checkpoints and have separate condition checkpoints and lineage records under `confirmation/`. Increasing the Imprint subset reuses completed rows in the same mode. Each Imprint trajectory runs 151 official Adam updates and retains the 150 and 151 snapshots. A partial trajectory restarts at its cover latent. The default `--imprint-inner-ckpt on` keeps the original UNet setting for Imprint. `off` uses a separate checkpoint lineage and still checkpoints each of the 50 inverse UNet calls. Each Imprint stage records synchronized setup time, synchronized mean time per update, and peak allocated and reserved CUDA memory. Key entropy is stored separately with owner-only permissions.
- Confirmation requires a v2 queue, calibration and Null checkpoints with matching digests. The lineage records the implementation and references the run, calibration, queue and asset-lock digests. If you retained the Null command's JSON output, pass `--null-summary PATH --null-summary-sha SHA` to compare it against a fresh reconstruction from the Null checkpoints.
- Offline `audit` takes `--queue`, `--queue-sha`, `--output`, `--run-sha`, and `--calibration-sha`. The default requires complete Core, Imprint and Null-200 evidence and also accepts the original full confirmation checkpoint layout. `--phase confirm-core` requires the complete 32-image Core panel and marks Imprint as `NOT_REQUESTED`. `--phase confirm-imprint` requires the requested Imprint scope. To audit Core, Null-200 and an Imprint subset together, pass `--imprint-per-block k` without a phase. Supply `--imprint-inner-ckpt off` when auditing evidence from that mode. The report gives each scope's denominator, per-block counts and per-arm condition results. Every row in an explicitly selected scope is required.

The Windows test suite exercises geometry, both semantic codec round trips, calibration feasibility and ties, PC verdicts, cohort exclusion, checkpoint replay, strict pairing, and FPR. It runs a synthetic two-image smoke through the workflow. The scaled PRC test runs when `galois` and `ldpc` are available offline. Real model compatibility, NaN behavior, runtime, and memory require an authorized GPU smoke.
