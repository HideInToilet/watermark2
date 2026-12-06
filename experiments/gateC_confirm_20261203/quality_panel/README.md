# Gate C quality panel

Run the scaffold from the repository root. The manifest builder reads annotations and hashes reference files. The evaluator reads cached feature exports. Neither command loads models or downloads weights.

## Cohorts

The COCO pilot uses 1,000 reference images. The full panel uses 4,998 MS-COCO val2017 images and ten paired generation seeds. Both use one validation caption per image, with captions that occur verbatim in the training annotation file excluded after stripping leading and trailing whitespace. Pick the lowest eligible caption ID for each image. Rank the images by the SHA-256 of the UTF-8 string `seed:image_id` and take the requested prefix. With the same seed and inputs, the pilot is nested inside the full panel.

The annotations on server 196 contain 5,000 val2017 image IDs and 25,014 validation captions. With the rule above, 4,999 images have an eligible caption, so the deterministic 4,998 panel leaves one eligible image outside the panel. The format and sample count follow Tripwire Section 5.4. Exact author image and caption IDs require the author selection manifest. Use `--authors-cohort` to supply a list of 4,998 objects with `image_id` and `caption_id`. The builder preserves those caption choices, validates them against the annotation files, and still uses the seed order to define the pilot. [Tripwire experimental setup](https://arxiv.org/html/2611.25226v1#S5.SS1) | [Tripwire quality protocol](https://arxiv.org/html/2611.25226v1#S5.SS4)

`--sdp-prompts` accepts a JSON list of 1,000 frozen evaluation rows with `id` and `prompt`. SDP reports CLIP only. Without that input the manifest marks SDP pending. The manifest reports exact COCO image-ID and reference-digest overlaps where available, plus normalized prompt overlaps with the Gate C source, I2P, and auxiliary cohorts. It also reports overlap with both null sets and with cross covers. Overlap is reported for the descriptive quality panel and remains visible if the pilot is later considered for development. [Stable-Diffusion-Prompts](https://huggingface.co/datasets/Gustavosta/Stable-Diffusion-Prompts)

~~~text
python -m experiments.gateC_confirm_20261203.quality_panel.build_manifest --panel coco1k --val-captions captions_val2017.json --train-captions captions_train2017.json --image-dir val2017 --gate-manifest gateC_manifest_v1.json --gate-protocol protocol.json --out coco1k.json
~~~

## Feature contracts and cache

The FID contract uses `pytorch-fid==0.3.0` and its TensorFlow-compatible Inception-v3 pool3 features. The CLIP contract uses `open_clip_torch==2.32.0`, ViT-g/14, and the `laion2b_s12b_b42k` Safetensors asset. The OpenCLIP asset has a full SHA-256 from the upstream file metadata. Record the full SHA-256 of the selected Inception checkpoint in the run plan once the file is provisioned. The scorer uses the pinned feature contracts and verifies the locally supplied checkpoint bytes when admitting a feature export. Feature extraction remains an external step to verify when compute is authorized. [Pinned FID model](https://github.com/mseitzer/pytorch-fid/blob/v0.3.0/src/pytorch_fid/inception.py) | [Pinned OpenCLIP configuration](https://github.com/mlfoundations/open_clip/blob/v2.32.0/src/open_clip/pretrained.py) | [OpenCLIP checkpoint metadata](https://huggingface.co/laion/CLIP-ViT-g-14-laion2B-s12B-b42K/tree/main)

Use the `pins` subcommand to print preprocessing contracts and their canonical SHA-256 values. An export is an NPZ containing `sample_ids` as a one-dimensional Unicode array and `features` as a two-dimensional finite float32 array. The rows must match manifest order. A companion request JSON contains these fields.

| Field | Contract |
| --- | --- |
| `manifest_sha256`, `preprocess_config_sha256`, `weight_sha256` | SHA-256 of the manifest bytes, the contract from `pins`, and the local checkpoint bytes |
| `feature_export_sha256` | SHA-256 of the input NPZ |
| `dataset`, `role` | Dataset COCO or SDP and role `reference_fid`, `generated_fid`, `clip_text`, or `clip_image` |
| `inputs` | Manifest-order objects with `sample_id` and `input_sha256`. Hash original reference bytes, generated image bytes, or the exact UTF-8 prompt as appropriate. |
| `method`, `seed` | Required for generated features. Use null or omit both for reference images and prompt text. |

The cache address combines the manifest, preprocessing and weight digests with the request digest. Each load rechecks the request, row identity and cached feature bytes. The `references` and `generated` fields below use **request digests**, computed as SHA-256 over Python's `json.dumps(request, sort_keys=True, allow_nan=False)` encoded as UTF-8. They are distinct from the cache file name.

~~~text
python -m experiments.gateC_confirm_20261203.quality_panel.evaluate pins
python -m experiments.gateC_confirm_20261203.quality_panel.evaluate cache --manifest coco1k.json --request feature-request.json --features features.npz --weights local-checkpoint --cache-dir cache
python -m experiments.gateC_confirm_20261203.quality_panel.evaluate evaluate --manifest coco1k.json --plan quality-plan.json --cache-dir cache --out quality-results.json
~~~

The plan names `manifest_sha256`, a `weight_sha256` object keyed by `fid` and `clip`, `baseline`, `candidate` and a list of integer `seeds`. Its `references.COCO` object contains `fid` and `clip_text` request digests. `generated[method][seed].COCO` contains `fid` and `clip_image` digests that must describe the same generated images. For a ready SDP cohort, supply `references.SDP.clip_text` and `generated[method][seed].SDP.clip_image`.

FID is computed per seed against the same real references using float64 moments. CLIP uses mean per-prompt image/text cosine. The report preserves seed scores and paired candidate-minus-baseline differences with a two-sided 95% Student t interval across seeds. Freeze optional `noninferiority_margins` in the plan using `coco_fid`, `coco_clip`, or `sdp_clip` and nonnegative magnitudes. FID uses the upper confidence limit against the margin. CLIP uses the lower confidence limit against the negative margin. The report includes the plan digest.
