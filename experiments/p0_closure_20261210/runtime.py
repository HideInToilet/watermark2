"""Offline SD 2.1 runtime built around Gate C and the pinned Imprint update."""

from contextlib import contextmanager
import copy
from hashlib import sha256
import math
import time

import numpy as np
from PIL import Image

from experiments.gateC_confirm_20261203 import gateC_core as core
from experiments.gateC_confirm_20261203.stageC2_pgd_pc import (
    inspect_purifier_metadata, pc_drift_dinov2, pc_drift_sscd, purify_batch_pc,
)
from experiments.gateE_sdxl_dct128.runtime import unet_checkpointing

from . import assets
from .protocol import APPD, PROTOCOL, SHELL_DINO, require

SIZE = (512, 512)


def rgb(image):
    return image.convert("RGB").resize(SIZE, Image.Resampling.BICUBIC)


def open_rgb(path):
    with Image.open(path) as image:
        return rgb(image)


def pixel_sha(image):
    return sha256(rgb(image).tobytes()).hexdigest()


def psnr(a, b):
    error = np.mean((np.asarray(rgb(a), dtype=np.float64) - np.asarray(rgb(b), dtype=np.float64)) ** 2)
    if not error:
        return PROTOCOL["psnr_max_db"]
    return min(PROTOCOL["psnr_max_db"], 10 * math.log10(255**2 / error))


def geometry(image, condition):
    im = rgb(image)
    if condition.startswith("rotate"):
        return im.rotate(int(condition[6:]), resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(0, 0, 0))
    fraction = {"crop85": .85, "crop75": .75, "cropscale75": .75}[condition]
    width = round(im.width * fraction)
    left = (im.width - width) // 2
    section = im.crop((left, left, left + width, left + width))
    if condition == "cropscale75":
        return section.resize(SIZE, Image.Resampling.BICUBIC)
    out = Image.new("RGB", SIZE)
    out.paste(section, (left, left))
    return out


def build_runtime():
    import sys

    sys.modules.setdefault("gateC_core", core)
    from diffusers import DDIMInverseScheduler, DPMSolverMultistepScheduler
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
    import torch
    from torch.utils.checkpoint import checkpoint
    import lpips
    from torchvision import transforms
    from transformers import AutoImageProcessor, AutoModel

    from experiments.gateC_confirm_20261203.post_gateC_prep.native_baselines import load_sembind_masker
    from experiments.gateC_confirm_20261203.stageC1_confirm100_runner import ModelSuite, apply_distortion
    from scripts.defense.run_published_imprint_full import official_update

    def load_diffusion(path):
        pipe = StableDiffusionPipeline.from_pretrained(
            str(path), torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False,
            local_files_only=True, use_safetensors=True,
        )
        pipe.set_progress_bar_config(disable=True)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, solver_order=1)
        require(pipe.scheduler.config.prediction_type == "epsilon", f"Unexpected prediction type: {path}")
        for module in (pipe.vae, pipe.unet, pipe.text_encoder):
            module.requires_grad_(False).eval()
        return pipe

    def make_img2img(pipe):
        image_pipe = StableDiffusionImg2ImgPipeline(
            vae=pipe.vae, unet=pipe.unet, tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder,
            scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, solver_order=1),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False,
        )
        image_pipe.set_progress_bar_config(disable=True)
        return image_pipe

    class Runtime(ModelSuite):
        def __init__(self):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            self.pipe = load_diffusion(assets.SD21).to("cuda")
            self.inv_sched = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)
            self.img2img = make_img2img(self.pipe)
            self.pipe_sd15 = None
            self.img2img_sd15 = None
            self.sscd_model = torch.jit.load(str(assets.SSCD), map_location="cuda").eval()
            for parameter in self.sscd_model.parameters():
                parameter.requires_grad_(False)
            self.sscd_tf = transforms.Compose([
                transforms.Resize((320, 320)), transforms.ToTensor(),
                transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
            ])
            self.dino_proc = AutoImageProcessor.from_pretrained(str(assets.DINO), local_files_only=True)
            self.dino_model = AutoModel.from_pretrained(
                str(assets.DINO), local_files_only=True, use_safetensors=True).cpu().eval().requires_grad_(False)
            self.sb_hasher = load_sembind_masker(assets.SEMBIND_SOURCE, assets.MASKER).cpu().eval().requires_grad_(False)
            self.lpips_fn = lpips.LPIPS(net="alex", pnet_rand=True, verbose=False)
            backbone = torch.load(assets.ALEXNET, map_location="cpu", weights_only=True)
            for feature_slice in self.lpips_fn.net.children():
                feature_slice.load_state_dict({name: backbone["features." + name]
                                               for name in feature_slice.state_dict()}, strict=True)
            self.lpips_fn.cuda().eval().requires_grad_(False)
            self.vae_fp32 = copy.deepcopy(self.pipe.vae).float().cpu().eval()
            self.unet_bf16 = None
            self.update = official_update(assets.UPSTREAM)
            self.mean = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
            self.std = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
            actual = inspect_purifier_metadata(self)
            expected = {"pipeline_class": "StableDiffusionImg2ImgPipeline",
                        "scheduler_class": "DPMSolverMultistepScheduler", "solver_order": 1,
                        "prediction_type": "epsilon", "timesteps": list(range(50, 0, -5)),
                        "n_denoising_steps": 10, "strength": .05, "num_inference_steps_total": 200,
                        "guidance_scale": 1., "prompt": "",
                        "vae_encode_mode": "posterior_sample_seeded_via_img2img_prepare_latents"}
            for name in expected:
                require(actual[name] == expected[name], f"Purifier metadata mismatch: {name}")
            self.purifier_metadata = actual

        def generate(self, prompt, latent):
            require(np.asarray(latent).shape == (4, 64, 64) and np.isfinite(latent).all(), "Invalid generation input")
            return rgb(self.generate_native([prompt], np.asarray(latent)[None], bs=1)[0])

        def invert(self, image):
            z = self.invert_plain_ddim([rgb(image)], bs=1)[0]
            require(np.isfinite(z).all(), "Nonfinite DDIM inversion")
            return z

        def distortion(self, image, name, seed):
            if name == "clean":
                return rgb(image)
            if name == "vae_rt":
                return rgb(self.vae_roundtrip([rgb(image)], bs=1)[0])
            if name == "regen_s06":
                return rgb(self.regen_s06([rgb(image)], seed, bs=1)[0])
            return rgb(apply_distortion(rgb(image), name, seed))

        def regen_sd15(self, image, strength, seed):
            if self.pipe_sd15 is None:
                self.pipe_sd15 = load_diffusion(assets.SD15)
                self.img2img_sd15 = make_img2img(self.pipe_sd15)
            self.pipe.to("cpu")
            torch.cuda.empty_cache()
            try:
                self.img2img_sd15.to("cuda")
                with torch.no_grad():
                    out = self.img2img_sd15(
                        prompt="", image=rgb(image), strength=strength, num_inference_steps=50,
                        guidance_scale=1., generator=torch.Generator(device="cuda").manual_seed(seed),
                    ).images[0]
            finally:
                self.img2img_sd15.to("cpu")
                torch.cuda.empty_cache()
                self.pipe.to("cuda")
            return rgb(out)

        def sscd(self, image):
            features = self.encode_sscd([rgb(image)], bs=1)[0]
            require(features.shape == (512,) and np.isfinite(features).all()
                    and abs(np.linalg.norm(features) - 1.) < 1e-5, "Invalid SSCD feature")
            return features

        def feature(self, image, arm):
            if arm in (APPD, SHELL_DINO):
                return self.encode_dinov2_128([rgb(image)], bs=1)[0]
            return self.sscd(image)

        def fidelity(self, reference, candidate):
            a, b = rgb(reference), rgb(candidate)
            features = self.encode_sscd([a, b], bs=2)
            return {"lpips": self.lpips_pair([a], [b])[0], "sscd": float(features[0] @ features[1]),
                    "psnr": psnr(a, b)}

        def purify(self, image, seed):
            return rgb(purify_batch_pc(self, [rgb(image)], base_seed=seed, bs=1)[0])

        def drift(self, feature, image, arm, q, seed):
            purified = self.feature(self.purify(image, seed), arm)
            return (pc_drift_dinov2(feature, purified) if arm in (APPD, SHELL_DINO)
                    else pc_drift_sscd(feature, purified, q))

        def image_tensor(self, image):
            return torch.from_numpy(np.array(rgb(image), dtype=np.float32) / 255.).permute(2, 0, 1)[None].cuda()

        @staticmethod
        def as_image(tensor):
            require(bool(torch.isfinite(tensor).all()), "Nonfinite RGB candidate")
            return Image.fromarray(tensor.detach().clamp(0., 1.).mul(255).round().byte()
                                   .squeeze(0).permute(1, 2, 0).cpu().numpy())

        def differentiable_sscd(self, image):
            f = torch.nn.functional
            resized = f.interpolate(image, (320, 320), mode="bilinear", align_corners=False, antialias=True)
            return f.normalize(self.sscd_model((resized - self.mean) / self.std).float(), dim=-1)

        def forward_rgb(self, tensor, image):
            exact = self.image_tensor(image)
            return tensor + (exact - tensor).detach()

        def latent_rgb(self, x):
            return self.vae_fp32.encode(2. * x - 1.).latent_dist.mean * self.pipe.vae.config.scaling_factor

        def quantized_rgb(self, x):
            return self.forward_rgb(x, self.as_image(x))

        @contextmanager
        def measure(self):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            timing = {}
            yield timing
            torch.cuda.synchronize()
            timing.update(seconds=time.perf_counter() - start,
                          peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                          peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)

        @contextmanager
        def imprint_models(self):
            if self.unet_bf16 is None:
                self.unet_bf16 = copy.deepcopy(self.pipe.unet).to(
                    device="cpu", dtype=torch.bfloat16, memory_format=torch.channels_last).eval()
            self.unet_bf16.cuda()
            self.vae_fp32.cuda()
            try:
                with unet_checkpointing(self.unet_bf16, "on"):
                    yield
            finally:
                self.unet_bf16.cpu()
                self.vae_fp32.cpu()
                torch.cuda.empty_cache()

        def imprint(self, cover, target, steps, penalty=None, center=None, budget=None):
            f = torch.nn.functional
            with self.imprint_models():
                with torch.no_grad():
                    initial = self.latent_rgb(self.image_tensor(cover))
                    pe = self.encode_prompt_embeds(self.pipe, [""], do_cfg=False).to(torch.bfloat16)
                target_t = torch.from_numpy(np.asarray(target)[None]).cuda().float()
                z0 = torch.nn.Parameter(initial)
                optim = torch.optim.Adam([z0], lr=.01)
                center_t = self.image_tensor(center) if center is not None else None

                def diffpipe(current, prompt, guidance_scale):
                    require(prompt == "" and guidance_scale == 1., "Unexpected pinned Imprint conditioning")
                    self.inv_sched.set_timesteps(50, device="cuda")
                    lat = current * self.inv_sched.init_noise_sigma
                    for t in self.inv_sched.timesteps:
                        def predict(value, timestep):
                            prediction = self.unet_bf16(
                                value.to(dtype=torch.bfloat16, memory_format=torch.channels_last), timestep,
                                encoder_hidden_states=pe, return_dict=False)[0]
                            return prediction.float()
                        model_input = self.inv_sched.scale_model_input(lat, t)
                        pred = checkpoint(predict, model_input, t, use_reentrant=False)
                        lat = self.inv_sched.step(pred, t, lat, return_dict=False)[0]
                    return lat

                def decode():
                    decoded = (self.vae_fp32.decode(z0 / self.pipe.vae.config.scaling_factor,
                                                    return_dict=False)[0] / 2. + .5).clamp(0., 1.)
                    if center_t is not None:
                        clipped = torch.clamp(decoded, center_t - budget / 255., center_t + budget / 255.)
                        decoded = decoded + (clipped - decoded).detach()
                    return self.quantized_rgb(decoded)

                scope = {"torch": torch, "optim": optim, "z0": z0, "diffpipe": diffpipe, "zT_retrieved": target_t}
                loss_trace = []
                start = time.perf_counter()
                for step in range(1, steps + 1):
                    if penalty is None:
                        exec(self.update, scope)
                        loss = scope.pop("l")
                    else:
                        optim.zero_grad()
                        loss = f.mse_loss(diffpipe(z0, "", 1.), target_t) + penalty(decode(), step)
                        loss.backward()
                        optim.step()
                    last_loss = float(loss.detach())
                    loss_trace.append(last_loss)
                    require(math.isfinite(last_loss) and bool(torch.isfinite(z0).all()), "Nonfinite Imprint optimization")
                    if step == 1 or step % 25 == 0 or step == steps:
                        print(f"Imprint {step}/{steps} loss {last_loss:.6g}", flush=True)
                with torch.no_grad():
                    return self.as_image(decode()), {"updates": steps, "inversion_steps": 50,
                                                     "initial_loss": loss_trace[0], "loss": loss_trace[-1],
                                                     "seconds": time.perf_counter() - start}
    return Runtime()
