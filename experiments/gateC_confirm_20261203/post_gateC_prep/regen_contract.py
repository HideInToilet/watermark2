"""Offline asset and execution contracts for the published regeneration controls."""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..stageC2_pgd_pc import file_sha256


WAVES_REVISION = "1477635d306d6f8c77a588e6441bd4ba301a1f7a"
WAVES_REGEN_SHA256 = "d77e552a5bd66a708b7fac566050d20a0e2fc7814b575ef29bc759577f34d039"
RESD_REVISION = "2637dd2c3b84a3037dd3940b401090e8bcebe1f6"
RESD_SOURCE_SHA256 = "2ede30e4f1d4ceb94e25c1466fd4b0ed188e36bdde3f252e67dd704707191316"
SD14_FP16_REVISION = "2880f2ca379f41b0226444936bb7a6766a227587"
SD14_SCHEDULER_SHA256 = "679657e15ce53646ce3d95fd9bae9ab0902161ad2e0ce6c1025e09037e5c63a1"
DIFFUSERS_VERSION = "0.23.1"
COMPRESSAI_VERSION = "1.2.4"
VAE_QUALITY = 5
VAE_METRIC = "mse"
VAE_CHECKPOINT = "bmshj2018-factorized-prior-5-866ba797.pth.tar"
IMAGE_SIZE = (512, 512)
NOISE_TIMESTEP = 30
TRAIN_TIMESTEPS = 1000
INFERENCE_STEPS = 50
STEP_OFFSET = 1
HEAD_START_INDEX = INFERENCE_STEPS - max(NOISE_TIMESTEP // 20, 1)


def pinned_pndm_timesteps() -> tuple[int, ...]:
    """Discrete v0.23.1 PNDM leading grid with skip_prk_steps and steps_offset=1."""
    spacing = TRAIN_TIMESTEPS // INFERENCE_STEPS
    leading = tuple(i * spacing + STEP_OFFSET for i in range(INFERENCE_STEPS))
    return (leading[-1], leading[-2], *reversed(leading[:-1]))


def regeneration_manifest() -> dict:
    """Describe the resolved public-code path and the outstanding asset checks."""
    timesteps = pinned_pndm_timesteps()
    return {
        "status": "offline_contract",
        "paper": "https://arxiv.org/html/2611.25226v1#S5.SS3",
        "waves": {
            "revision": WAVES_REVISION, "regen_source_sha256": WAVES_REGEN_SHA256,
            "source": f"https://github.com/umd-huang-lab/WAVES/blob/{WAVES_REVISION}/regeneration/regen.py",
        },
        "regen_diff": {
            "model_id": "CompVis/stable-diffusion-v1-4",
            "model_revision": SD14_FP16_REVISION, "model_branch": "fp16", "weight_dtype": "float16",
            "pipeline": "ReSDPipeline", "pipeline_revision": RESD_REVISION, "pipeline_sha256": RESD_SOURCE_SHA256,
            "pipeline_source": f"https://github.com/XuandongZhao/WatermarkAttacker/blob/{RESD_REVISION}/regen_pipe.py",
            "dependencies": {
                "diffusers": DIFFUSERS_VERSION, "transformers": "4.32.1", "torch": "2.1.0",
            },
            "scheduler": {
                "class": "PNDMScheduler", "config_sha256": SD14_SCHEDULER_SHA256,
                "beta_schedule": "scaled_linear", "beta_start": 0.00085, "beta_end": 0.012,
                "train_timesteps": TRAIN_TIMESTEPS, "skip_prk_steps": True, "steps_offset": STEP_OFFSET,
                "set_alpha_to_one": False,
            },
            "noise_timestep": NOISE_TIMESTEP,
            "inference_steps": INFERENCE_STEPS, "head_start_index": HEAD_START_INDEX,
            "scheduler_entries": list(timesteps),
            "executed_unet_timesteps": list(timesteps[HEAD_START_INDEX:]),
            "prompt": "", "guidance_scale": 7.5, "eta": 0.0,
            "input": "512x512 RGB, scaled to [-1, 1] before VAE encode",
            "vae_mode": "posterior sample with generator seed 1024 and VAE scaling factor",
            "forward_noise_rng": "WAVES uses the active Torch RNG for forward noise",
            "scope": (
                "Public-code reconstruction using WAVES arguments, Zhao's separately released pipeline, "
                "and the scheduler from the SD 1.4 fp16 snapshot. Check runtime parity before claiming "
                "equivalence to the Tripwire experiment."
            ),
        },
        "regen_vae": {
            "dependencies": {"compressai": COMPRESSAI_VERSION}, "factory": "compressai.zoo.bmshj2018_factorized",
            "quality": VAE_QUALITY, "metric": VAE_METRIC, "checkpoint": VAE_CHECKPOINT,
            "checkpoint_url": f"https://compressai.s3.amazonaws.com/models/v1/{VAE_CHECKPOINT}",
            "input": "PIL RGB, bicubic resize to 512x512, float32 NCHW in [0,1]",
            "reconstruction": "eval forward x_hat, clipped to [0,1], float-to-uint8 truncation",
            "scope": "WAVES factorized-codec forward path through CompressAI v1.2.4.",
        },
    }


def verify_diffusion_source_files(waves_source: Path, pipeline_source: Path, scheduler_config: Path) -> None:
    """Verify offline implementation/config assets before separately authorizing model execution."""
    for path, expected, label in (
        (waves_source, WAVES_REGEN_SHA256, "WAVES regeneration source"),
        (pipeline_source, RESD_SOURCE_SHA256, "Zhao ReSDPipeline source"),
        (scheduler_config, SD14_SCHEDULER_SHA256, "SD 1.4 scheduler config"),
    ):
        if file_sha256(path) != expected:
            raise ValueError(f"{label} digest differs from the pinned artifact")


def verify_diffusion_schedule(
    *, model_revision: str, pipeline_class: str, scheduler_class: str, diffusers_version: str,
    noise_timestep: int, timesteps, head_start_index: int,
) -> None:
    observed = (model_revision, pipeline_class, scheduler_class, diffusers_version, noise_timestep,
                tuple(timesteps), head_start_index)
    expected = (SD14_FP16_REVISION, "ReSDPipeline", "PNDMScheduler", DIFFUSERS_VERSION, NOISE_TIMESTEP,
                pinned_pndm_timesteps(), HEAD_START_INDEX)
    if observed != expected:
        labels = ("model revision", "pipeline class", "scheduler class", "Diffusers version", "noise timestep",
                  "scheduler entries", "head-start index")
        differences = ", ".join(label for label, a, b in zip(labels, observed, expected) if a != b)
        raise ValueError(f"Regeneration schedule differs in {differences}")


def verify_compressai_api(factory, installed_version: str) -> None:
    """Check the pinned factory signature without constructing a model."""
    if installed_version != COMPRESSAI_VERSION or factory.__name__ != "bmshj2018_factorized":
        raise ValueError("Expected the CompressAI 1.2.4 bmshj2018_factorized factory")
    parameters = inspect.signature(factory).parameters
    if ("quality" not in parameters or "metric" not in parameters or "pretrained" not in parameters
            or parameters["metric"].default != VAE_METRIC or parameters["pretrained"].default is not False):
        raise ValueError("CompressAI factorized factory signature differs from the pinned API")


def vae_input_rgb(image: Image.Image) -> np.ndarray:
    """Match the published WAVES RGB resize and torchvision ToTensor contract."""
    rgb = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BICUBIC)
    pixels = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)
    return np.ascontiguousarray(pixels[None] / np.float32(255))


def vae_output_rgb(x_hat) -> Image.Image:
    """Match the clipped, truncating float-to-PIL conversion of the WAVES codec path."""
    data = np.asarray(x_hat, dtype=np.float32)
    if data.shape != (1, 3, *IMAGE_SIZE) or not np.isfinite(data).all():
        raise ValueError("Expected a finite codec reconstruction shaped 1x3x512x512")
    pixels = (np.clip(data[0], 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)
    return Image.fromarray(pixels)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    print(json.dumps(regeneration_manifest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
