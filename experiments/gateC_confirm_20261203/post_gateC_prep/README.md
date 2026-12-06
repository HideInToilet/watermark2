# Post-Gate-C offline contracts

These modules cover latent geometry, baseline decisions and published regeneration dependencies. The tests use synthetic arrays and a synthetic masker checkpoint. RGB experiments require authorized compute, model assets and the frozen evaluation plans.

## Native Gaussian Shading and GS-S

The native Gaussian Shading entry points accept a 256-bit owner message and per-image 32-byte ChaCha20 key with a 12-byte nonce. The message occupies `4x8x8` before spatial tiling. The counter-zero ChaCha20 stream encrypts the 16,384 packed bits, and the encoder samples the corresponding negative or positive half of a unit Gaussian. The original spatial tile layout is reversed during decoding. A 32-of-64 vote decodes to zero. The fixed repository decision is `BA > 181/256`. Its ideal binomial tail is about `5.635e-12` for independent fair matches, which holds in the ideal model averaged over a fresh uniform owner message. The formula does not estimate RGB false positives, fixed-message tie effects, or multiple-key search rates. [Official Gaussian Shading implementation](https://github.com/bsmhmmlf/Gaussian-Shading/blob/09c678fadc7545acf7be12647ddf2a5e66f6a9dc/watermark.py) | [ChaCha20 test vectors](https://www.rfc-editor.org/rfc/rfc8439#appendix-A.1)

The GS-S entry points use the full released 1,024-bit `AttnSupConHashingModel` and DINOv2-Giant CLS features. They apply the keyed, tiled sign mask with ratio 1.0 for GS, using the auxiliary image at embedding and the query image at verification. Verification unbinds the inverted latent and applies the same native GS decision. The paper's image protocol uses SD 2.1 Base, 50-step DPM-Solver generation at guidance 7.5, and 50-step Hong exact inversion of order 0. The pinned loader checks the official masker source and recorded checkpoint digest before loading it on CPU. The image and inversion path still needs a runtime reproduction. Gate C's Appendix D arm uses the first 128 masker bits in a GS++ magnitude commitment, with its own scorer and thresholds. [SemBind proceedings](https://proceedings.mlr.press/v306/zhang26hj.html) | [Released SemBind model](https://github.com/XinZhang1999/SemBind/blob/337c9f90a150157ac1d410208ae20e6530ca8cdd/model.py)

The proposed channel by hash control crosses AdjSwap and full reflection with SSCD projection and DINOv2 plus the first 128 SemBind bits. Each cell uses a 128-bit commitment, spatial GS++, the same prompts, keys and verification budget, and hard bit agreement. The hash factor excludes the scorer. Channel-specific slot and codeword lengths are part of the channel factor. The mechanistic panel disables the reference veto uniformly and reserves the deployed reference-field decision for its corresponding baseline. The 128-bit AdjSwap cell needs fresh development and calibration before confirmation.

## Regeneration asset and schedule pins

Run the following to print the offline asset and schedule contract from the repository root.

~~~text
python -m experiments.gateC_confirm_20261203.post_gateC_prep.regen_contract
~~~

Tripwire specifies SD 1.4 at training timestep 30/1000. The public-code reconstruction combines the pinned WAVES call arguments, Zhao's separately released `ReSDPipeline`, and PNDM from the SD 1.4 fp16 snapshot. In this pinned reconstruction, PNDM exposes 51 scheduler entries for the 50-step grid. WAVES selects index 49, so the UNet sees `[21, 1]` after noising at timestep 30. Stock Diffusers 0.23.1 supplies PNDM. It requires the separate ReSD class for the latent head-start interface. Runtime schedule parity with Tripwire remains unverified. [Tripwire robustness protocol](https://arxiv.org/html/2611.25226v1#S5.SS3) | [WAVES regeneration source](https://github.com/umd-huang-lab/WAVES/blob/1477635d306d6f8c77a588e6441bd4ba301a1f7a/regeneration/regen.py) | [Zhao ReSDPipeline](https://github.com/XuandongZhao/WatermarkAttacker/blob/2637dd2c3b84a3037dd3940b401090e8bcebe1f6/regen_pipe.py) | [PNDM source](https://github.com/huggingface/diffusers/blob/v0.23.1/src/diffusers/schedulers/scheduling_pndm.py)

The VAE contract uses CompressAI 1.2.4 with the MSE-trained `bmshj2018-factorized` quality-5 asset. The published class converts the image to RGB, resizes to 512x512, runs the codec's evaluation forward pass, and clips and converts `x_hat` to RGB. The WAVES convenience wrapper passes `quality` to a class constructor that expects `strength`, so the contract follows the direct class and codec API. The API and RGB conversion tests use synthetic inputs. [WAVES codec implementation](https://github.com/umd-huang-lab/WAVES/blob/1477635d306d6f8c77a588e6441bd4ba301a1f7a/regeneration/regen.py) | [CompressAI 1.2.4 model zoo](https://github.com/InterDigitalInc/CompressAI/blob/v1.2.4/compressai/zoo/image.py)

## SDXL layout

The proposed SDXL grid has `4x128x128` latents. It scales AdjSwap-64 to 4,096 pairs and DCT-Shell-128 to 8,192 slots. The DCT-II shell cutoff moves from radius 24 on a 64 grid to radius 48 on a 128 grid, keeping the cutoff at 0.1875 cycles per latent sample. The equality is in sample-normalized frequency.

At fixed signs and pair order, the magnitude swap is an involution, and selection uses unordered gaps. Independent fair padded bits preserve the input magnitude law because the transformations leave the selected set invariant. Consequently, with independent fair original signs and independent half-normal magnitudes, the output has standard Gaussian marginals. The synthetic checks exercise the implementation with independent draws, a Kolmogorov-Smirnov statistic and moments. Same-written-sign neighbors preserve 2x2 Haar-LL sums. Pairing on noiseless signs can leak into Haar-LL if a written sign differs. A separate test reproduces that case.

The blind GS++ geometry reserves 32,768 coordinates each for PRC and the GS owner stream, allowing 128 repetitions of each of 256 owner bits. The proposed 16,815 raw-match point has an ideal single-key i.i.d. sign tail of about `9.84e-7`. An SDXL port needs fresh keys, SDXL-only calibration and an empirical RGB null audit before a deployment claim.
