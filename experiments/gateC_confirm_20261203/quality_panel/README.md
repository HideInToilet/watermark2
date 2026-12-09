# P1 offline COCO quality panel

The P1 runner generates the four paired SD 2.1 Base arms on the fixed COCO-1K cohort. It reports FID against the eligible COCO `val2017` reference images, unscaled paired CLIP cosine, and LPIPS and PSNR against the unwatermarked and bare GS++ releases. `--smoke` uses the first eight frozen pairs. `--run-full` uses all 1,000 pairs. Give each run a dedicated output directory.

| Host | Authorized physical `--gpu` | Output parent |
| --- | --- | --- |
| `196` | `0` or `1` | `/data/liyanlei/watermark2_exp/p1_coco1k_quality` |
| `249` | `5` or `7` | `/data0/liyanlei/watermark_research/gateD_quality_panel` |

Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Set `CUDA_VISIBLE_DEVICES` to the single physical UUID for the selected slot in `tools/repo_policy/policy.py`. Use `/data/liyanlei/envs/stego_attack/bin/python` on `196`. On `249` use `envs/semantic_forgery_py310/bin/python` under the policy workspace, with `envs/phase1_prc_extra` on `PYTHONPATH`. The entry point requires an idle device and verifies the matching physical UUID.

```bash
python -B -m experiments.gateC_confirm_20261203.quality_panel.run_p1 \
  --host 249 --gpu 7 --smoke \
  --val-captions "$VAL_CAPTIONS" --train-captions "$TRAIN_CAPTIONS" \
  --image-dir "$COCO_VAL2017" --gate-d-manifest "$FROZEN_EXCLUSION_MANIFEST" \
  --asset-lock "$ASSET_LOCK" --output "$OUTPUT" \
  --pytorch-fid-lib "$FID_LIB" --fid-weights "$FID_WEIGHTS" \
  --clip-backend transformers_vitl14 --clip-model-dir "$CLIP_MODEL_DIR"
```

On `196`, give both `--render-shard` processes the same dedicated full output directory and frozen `--manifest`, with the GPU 0 or 1 UUID visible to each process. GPU 0 renders the even manifest positions and GPU 1 renders the odd positions. Each writes its own `gpu0` or `gpu1` release tree and `P1_SHARD_DONE` receipt. After both processes succeed, run `--merge-shards` on GPU 0 with the same arguments and full output directory. The merger checks every release against the shared run and the shard receipt, computes the metrics over all 1,000 pairs, and writes `coco1k.json` and then `P1_COCO1K_DONE`.

Keep smoke output in a separate directory. The smoke process writes `smoke.json` and exits with a failure when PSNR includes positive infinity, including self-pairings with zero mean squared error. The report preserves these values as `"Infinity"`.

Use absolute asset paths. `--pytorch-fid-lib` points to the parent of `pytorch_fid/` containing the published `__init__.py` and `inception.py` from version 0.3.0. `--fid-weights` points to the published TensorFlow-compatible Inception weights with SHA-256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`. On `249` these are `assets/lib` and `assets/fid.pth` under `/data0/liyanlei/watermark_research/runs/rgb_moments_phase1_20261120`.

The default `transformers_vitl14` backend loads the local CLIP ViT-L/14 `CLIPModel` and `CLIPProcessor` in offline mode. It uses the Stage 6A image processor, text padding and truncation to a maximum of 77 tokens, and 768-dimensional L2-normalized projections. By default the runner resolves `genstego_sota_assets/model_weights/mas_grdh/clip/clip-vit-large-patch14-local` under the account data directory on either host. `--clip-model-dir` selects a different local directory. The optional `openclip_vitg14` backend uses `open_clip_torch==2.32.0` and the frozen local ViT-g-14 checkpoint from `paths.clip` in its asset lock. Its projections have 1,024 dimensions. Each run and feature cache records its `clip_backend`.

The asset lock sets `clip_backend` and provides `paths.alexnet` and `paths.lpips_linear`. Its `sha256` object has exactly `fid`, `clip`, `alexnet`, `lpips_linear`, `sd21`, `dino`, `masker`, `sembind_source`, `sscd`, and `projections`. For a directory digest, hash UTF-8 lines `<file SHA-256><two spaces><POSIX relative filename>\n` in relative-name order. For SD 2.1 and DINOv2 use all tree files. For Transformers CLIP use `config.json`, `merges.txt`, `model.safetensors`, `preprocessor_config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`, and `vocab.json`. The audited Stage 6A directory has the eight-file digest `69cb21c8a290d342ff7812f8f5eae72636ddf0114dabbe697d2ff33cc0fa5bc3`.

The standalone `evaluate.py` workflow continues to accept feature exports under its frozen FID and OpenCLIP ViT-g-14 contract. Its `pins` subcommand prints the expected extraction and preprocessing digests.
