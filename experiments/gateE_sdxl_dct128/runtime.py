"""Lazy, batch-one SDXL runtime for the offline 24 GB RTX 3090 profile."""

from contextlib import contextmanager
import gc
import io
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..gateC_confirm_20261203.post_gateC_prep.native_baselines import load_sembind_masker
from ..gateC_confirm_20261203.stageC2_pgd_pc import pc_drift_dinov2, pc_drift_sscd, purify_batch_pc
from .protocol import (APPD, DISTORTIONS, GUIDANCE, INNER_CHECKPOINT_MODES, PC_STEPS, PC_STRENGTH,
                       REGEN_STRENGTH, RESOLUTION, STEPS, require)
from .carrier import SHAPE, latent


SIZE = (RESOLUTION, RESOLUTION)


def rgb1024(image):
    return image.convert("RGB").resize(SIZE, Image.Resampling.BICUBIC)


def distort(image, condition, seed):
    """Gate C's locked RGB transforms, evaluated at the SDXL image size."""
    require(condition in DISTORTIONS and image.size == SIZE, "Invalid distortion input")
    if condition.startswith("jpeg"):
        stream = io.BytesIO()
        image.save(stream, format="JPEG", quality=int(condition[4:]))
        stream.seek(0)
        with Image.open(stream) as jpeg:
            return jpeg.convert("RGB")
    if condition == "blur3":
        return image.filter(ImageFilter.GaussianBlur(radius=3.0))
    if condition == "resize05":
        return image.resize((512, 512), Image.Resampling.BICUBIC).resize(SIZE, Image.Resampling.BICUBIC)
    rng = np.random.default_rng(seed)
    side = RESOLUTION // 2
    x, y = rng.integers(0, RESOLUTION - side + 1, size=2)
    erased = image.copy()
    ImageDraw.Draw(erased).rectangle((int(x), int(y), int(x + side), int(y + side)), fill=(0, 0, 0))
    return erased


@contextmanager
def unet_checkpointing(unet, mode):
    require(mode in INNER_CHECKPOINT_MODES, "Invalid UNet inner checkpoint mode")
    attributes = ("gradient_checkpointing", "_gradient_checkpointing_func", "training")
    modules = tuple(unet.modules())
    missing = object()
    previous = [(module, name, getattr(module, name, missing)) for module in modules
                for name in attributes]
    try:
        if mode == "on":
            unet.enable_gradient_checkpointing()
            # Diffusers 0.29 checks the block's training flag before checkpointing.
            # Set it on those blocks only so their dropout children stay in eval mode.
            for module in modules:
                if getattr(module, "gradient_checkpointing", False):
                    module.training = True
        else:
            unet.disable_gradient_checkpointing()
        yield
    finally:
        for module, name, value in previous:
            if value is not missing:
                setattr(module, name, value)
            elif hasattr(module, name):
                delattr(module, name)


class SDXLRuntime:
    def __init__(self, paths, variant, dtype, upstream):
        import torch
        from diffusers import (DDIMInverseScheduler, DDIMScheduler, DPMSolverMultistepScheduler,
                               StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline)
        from scripts.defense.run_published_imprint_full import official_update

        require(torch.cuda.device_count() == 1, "Expected one bound CUDA device")
        require(dtype != "bf16" or torch.cuda.is_bf16_supported(), "Selected CUDA device lacks bf16")
        self.torch = torch
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        self.paths = paths
        self.metrics = []
        self.update = official_update(upstream)
        self.sscd = self.dino = self.hasher = None
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            str(paths["sdxl"]), torch_dtype=self.dtype, variant=variant, use_safetensors=True,
            local_files_only=True, add_watermarker=False)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()
        for name in ("unet", "vae", "text_encoder", "text_encoder_2"):
            getattr(self.pipe, name).eval().requires_grad_(False)
        config = self.pipe.scheduler.config
        self.forward = DPMSolverMultistepScheduler.from_config(config, solver_order=1)
        self.ddim = DDIMScheduler.from_config(config)
        self.inverse = DDIMInverseScheduler.from_config(config)
        self.pipe.scheduler = self.forward
        self.i2i = StableDiffusionXLImg2ImgPipeline(**self.pipe.components, add_watermarker=False)
        self.i2i.set_progress_bar_config(disable=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.conditioning = None

    def clean_cuda(self):
        gc.collect()
        self.torch.cuda.empty_cache()

    @contextmanager
    def measure(self, name):
        cuda = self.torch.cuda
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        metrics = {"stage": name}
        yield metrics
        cuda.synchronize()
        metrics.update(seconds=time.perf_counter() - start,
                       allocated_mib=cuda.max_memory_allocated() / 2**20,
                       reserved_mib=cuda.max_memory_reserved() / 2**20)
        self.metrics.append(metrics)

    def cuda_time(self):
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def generator(self, seed):
        return self.torch.Generator(device="cuda").manual_seed(seed)

    def checked_tensor(self, values, label):
        if not bool(self.torch.isfinite(values).all()):
            raise FloatingPointError(f"Nonfinite SDXL {label}")
        return values

    @contextmanager
    def float_vae(self):
        vae = self.pipe.vae
        vae.to(device="cuda", dtype=self.torch.float32)
        try:
            yield vae
        finally:
            vae.to(device="cpu", dtype=self.dtype)
            self.clean_cuda()

    def encode_image(self, image, *, reference=False):
        array = np.asarray(rgb1024(image), dtype=np.float32) / 127.5 - 1
        pixels = self.torch.from_numpy(array).permute(2, 0, 1)[None].cuda()
        with self.torch.no_grad(), self.float_vae() as vae:
            encoded = vae.encode(pixels).latent_dist.mean * vae.config.scaling_factor
        return self.checked_tensor(encoded, "VAE encode")

    def decode_image(self, z):
        with self.torch.no_grad(), self.float_vae() as vae:
            pixels = vae.decode(z.float() / vae.config.scaling_factor, return_dict=False)[0]
            self.checked_tensor(pixels, "VAE decode")
            rgb = (pixels[0].permute(1, 2, 0) / 2 + .5).clamp(0, 1).mul(255).round().byte().cpu().numpy()
        require(rgb.shape == (RESOLUTION, RESOLUTION, 3), "Unexpected SDXL RGB geometry")
        return Image.fromarray(rgb)

    def generate(self, prompt, seed, z=None, *, reprompt=False):
        stage = "reprompt" if reprompt else "generate"
        with self.measure(stage), self.torch.no_grad():
            self.pipe.to("cuda")
            self.pipe.scheduler = self.ddim if reprompt else self.forward
            try:
                input_z = None if z is None else self.torch.from_numpy(latent(z)).to("cuda", self.dtype)[None]
                output = self.pipe(prompt, height=RESOLUTION, width=RESOLUTION, latents=input_z,
                                   num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                                   generator=self.generator(seed), output_type="latent").images
                self.checked_tensor(output, stage)
            finally:
                self.pipe.scheduler = self.forward
                self.pipe.to("cpu")
                self.clean_cuda()
            return self.decode_image(output)

    def generate_native(self, prompt, seed):
        """Generate with the scheduler's native Gaussian latent and a frozen seed."""
        return self.generate(prompt, seed)

    def img2img(self, **kwargs):
        """Interface used by the existing Stage C2 PC purifier."""
        class Output:
            pass

        images, generators = kwargs.pop("image"), kwargs.pop("generator")
        require(len(images) == len(generators) == 1, "SDXL 3090 profile requires batch size one")
        with self.torch.no_grad():
            self.i2i.to("cuda")
            try:
                output = self.i2i(image=images, generator=generators, height=RESOLUTION, width=RESOLUTION,
                                  output_type="latent", **kwargs).images
                self.checked_tensor(output, "img2img")
            finally:
                self.i2i.to("cpu")
                self.clean_cuda()
            result = Output()
            result.images = [self.decode_image(output)]
        return result

    def regen(self, image, seed):
        with self.measure("regen06"):
            return self.img2img(prompt=[""], image=[image], generator=[self.generator(seed)],
                                guidance_scale=1.0, strength=REGEN_STRENGTH, num_inference_steps=STEPS).images[0]

    def purify(self, image, seed):
        require(PC_STRENGTH == .05 and PC_STEPS == 200, "Stage C2 purifier contract mismatch")
        with self.measure("purify"):
            return purify_batch_pc(self, [image], base_seed=seed, bs=1)[0]

    def encode_empty_prompt(self):
        if self.conditioning is None:
            self.pipe.text_encoder.cuda()
            self.pipe.text_encoder_2.cuda()
            try:
                with self.torch.no_grad():
                    enc, _, pooled, _ = self.pipe.encode_prompt(
                        "", device="cuda", num_images_per_prompt=1, do_classifier_free_guidance=False)
                    time_ids = self.torch.tensor([[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]],
                                                 device="cuda", dtype=enc.dtype)
                    self.conditioning = (enc, {"text_embeds": pooled, "time_ids": time_ids})
            finally:
                self.pipe.text_encoder.cpu()
                self.pipe.text_encoder_2.cpu()
                self.clean_cuda()
        return self.conditioning

    def invert_latent(self, z, *, differentiable=False):
        from torch.utils.checkpoint import checkpoint

        encoder, added = self.encode_empty_prompt()

        def predict(current, timestep):
            return self.pipe.unet(current.to(self.dtype), timestep, encoder_hidden_states=encoder,
                                  added_cond_kwargs=added, return_dict=False)[0].float()

        self.inverse.set_timesteps(STEPS, device="cuda")
        for t in self.inverse.timesteps:
            model_input = self.inverse.scale_model_input(z, t)
            out = checkpoint(predict, model_input, t, use_reentrant=False) if differentiable else predict(model_input, t)
            z = self.inverse.step(out, t, z, return_dict=False)[0]
        return self.checked_tensor(z, "DDIM50 latent")

    def invert(self, image):
        with self.measure("ddim50"), self.torch.no_grad():
            source = self.encode_image(image)
            self.pipe.unet.cuda()
            try:
                return self.invert_latent(source)[0].cpu().numpy()
            finally:
                self.pipe.unet.cpu()
                self.clean_cuda()

    def imprint(self, source, cover, steps, *, inner_ckpt="on"):
        # Execute the pinned update. Only the SDXL encoder and inverse adapter are supplied here.
        require(type(steps) is int and steps > 0, "Invalid Imprint update count")
        require(inner_ckpt in INNER_CHECKPOINT_MODES, "Invalid UNet inner checkpoint mode")
        with self.measure("imprint" + str(steps)) as metrics:
            setup_start = self.cuda_time()
            initial = self.encode_image(cover)
            reference = self.encode_image(source, reference=True)
            unet = self.pipe.unet
            try:
                unet.cuda()
                with self.torch.no_grad():
                    target = self.invert_latent(reference)
                setup_seconds = self.cuda_time() - setup_start
                with unet_checkpointing(unet, inner_ckpt):
                    z0 = self.torch.nn.Parameter(initial.detach().clone())
                    optim = self.torch.optim.Adam([z0], lr=.01)

                    def diffpipe(current, prompt, guidance_scale):
                        require(prompt == "" and guidance_scale == 1., "Unexpected published Imprint conditioning")
                        return self.invert_latent(current, differentiable=True)

                    scope = dict(torch=self.torch, optim=optim, z0=z0, diffpipe=diffpipe, zT_retrieved=target)
                    snapshots = {}
                    losses = []
                    adam_seconds = 0.0
                    for step in range(1, steps + 1):
                        update_start = self.cuda_time()
                        exec(self.update, scope)
                        adam_seconds += self.cuda_time() - update_start
                        losses.append(float(self.checked_tensor(scope.pop("l").detach(), "Imprint loss")))
                        self.checked_tensor(z0.detach(), "Imprint update")
                        if step >= steps - 1:
                            snapshots[step] = z0.detach().clone()
                    del scope, optim, z0, target
            finally:
                unet.cpu()
                self.clean_cuda()
            metrics.update(inner_checkpointing=inner_ckpt, setup_seconds=setup_seconds,
                           adam_updates=steps, adam_mean_seconds=adam_seconds / steps, loss_by_step=losses)
            return {step: self.decode_image(z) for step, z in snapshots.items()}

    def feature(self, arm, image):
        stage = "dino" if arm == APPD else "sscd"
        with self.measure(stage), self.torch.no_grad():
            feature = self.feature_dino(image) if arm == APPD else self.feature_sscd(image)
        return feature

    def feature_sscd(self, image):
        from torchvision import transforms

        if self.sscd is None:
            self.sscd = self.torch.jit.load(str(self.paths["sscd"]), map_location="cpu").eval()
            self.sscd_transform = transforms.Compose([
                transforms.Resize((320, 320)), transforms.ToTensor(),
                transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
            ])
        self.sscd.cuda()
        try:
            x = self.sscd_transform(image)[None].cuda()
            out = self.torch.nn.functional.normalize(self.sscd(x).float(), dim=-1)[0]
            require(tuple(out.shape) == (512,) and abs(float(out.norm()) - 1) < 1e-5, "Invalid SSCD embedding")
            return self.checked_tensor(out, "SSCD feature").cpu().numpy().astype(np.float64)
        finally:
            self.sscd.cpu()
            self.clean_cuda()

    def feature_dino(self, image):
        from transformers import AutoImageProcessor, AutoModel

        if self.dino is None:
            self.dino_proc = AutoImageProcessor.from_pretrained(str(self.paths["dino"]), local_files_only=True)
            self.dino = AutoModel.from_pretrained(str(self.paths["dino"]), local_files_only=True,
                                                 use_safetensors=True).eval()
            self.hasher = load_sembind_masker(self.paths["sembind_source"], self.paths["masker"])
        self.dino.cuda()
        self.hasher.cuda()
        try:
            inputs = self.dino_proc(images=[image], return_tensors="pt").to("cuda")
            cls = self.dino(**inputs).last_hidden_state[:, 0, :]
            cls = self.torch.nn.functional.normalize(cls, dim=1)
            feat = self.hasher.proj_head(self.hasher.encoder(cls))
            logits = self.checked_tensor(self.hasher.hash_head(feat), "DINO/SemBind logits")
            return (logits[0, :128] > 0).byte().cpu().numpy()
        finally:
            self.dino.cpu()
            self.hasher.cpu()
            self.clean_cuda()

    def drift(self, arm, before, after, projection):
        return pc_drift_dinov2(before, after) if arm == APPD else pc_drift_sscd(before, after, projection)
