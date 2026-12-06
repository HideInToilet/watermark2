from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.gateC_confirm_20261203.post_gateC_prep import regen_contract as regen


class TestRegenerationContract(TestCase):
    def test_published_noise_index_and_waves_pndm_suffix_are_distinct(self):
        data = regen.regeneration_manifest()["regen_diff"]
        self.assertEqual(data["model_id"], "CompVis/stable-diffusion-v1-4")
        self.assertEqual(data["noise_timestep"], 30)
        self.assertEqual(data["inference_steps"], 50)
        self.assertEqual(data["head_start_index"], 49)
        self.assertEqual(data["scheduler_entries"][:4], [981, 961, 961, 941])
        self.assertEqual(len(data["scheduler_entries"]), 51)
        self.assertEqual(data["executed_unet_timesteps"], [21, 1])
        self.assertEqual(data["dependencies"]["diffusers"], "0.23.1")

    def test_schedule_validation_rejects_generic_img2img_and_changed_grid(self):
        obs = dict(model_revision=regen.SD14_FP16_REVISION, pipeline_class="ReSDPipeline",
                   scheduler_class="PNDMScheduler", diffusers_version="0.23.1", noise_timestep=30,
                   timesteps=regen.pinned_pndm_timesteps(), head_start_index=49)
        regen.verify_diffusion_schedule(**obs)
        for change in (
            {"noise_timestep": 31}, {"scheduler_class": "DDIMScheduler"}, {"head_start_index": 48},
            {"pipeline_class": "StableDiffusionImg2ImgPipeline"}, {"timesteps": [981, 961, 21, 1]},
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "schedule differs"):
                regen.verify_diffusion_schedule(**{**obs, **change})

    def test_pinned_source_and_config_digests(self):
        with TemporaryDirectory() as directory:
            files = [Path(directory) / name for name in ("waves.py", "regen_pipe.py", "scheduler_config.json")]
            for path in files:
                path.write_bytes(path.name.encode())
            expected = [sha256(p.read_bytes()).hexdigest() for p in files]
            with patch.multiple(regen, WAVES_REGEN_SHA256=expected[0], RESD_SOURCE_SHA256=expected[1],
                                SD14_SCHEDULER_SHA256=expected[2]):
                regen.verify_diffusion_source_files(*files)
                files[1].write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "ReSDPipeline source"):
                    regen.verify_diffusion_source_files(*files)

    def test_compressai_factory_contract_is_checked_without_loading(self):
        def bmshj2018_factorized(quality, metric="mse", pretrained=False, progress=True, **kwargs):
            raise AssertionError("API inspection must not construct a model")

        regen.verify_compressai_api(bmshj2018_factorized, "1.2.4")
        with self.assertRaisesRegex(ValueError, "1.2.4"):
            regen.verify_compressai_api(bmshj2018_factorized, "1.2.5")
        vae = regen.regeneration_manifest()["regen_vae"]
        self.assertEqual((vae["quality"], vae["metric"]), (5, "mse"))
        self.assertEqual(vae["checkpoint"], "bmshj2018-factorized-prior-5-866ba797.pth.tar")

    def test_synthetic_waves_rgb_in_and_clipped_truncating_rgb_out(self):
        source = Image.new("RGBA", (12, 7), (10, 20, 250, 255))
        tensor = regen.vae_input_rgb(source)
        self.assertEqual(tensor.shape, (1, 3, 512, 512))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_allclose(tensor[0, :, 250, 250], np.array([10, 20, 250]) / 255)
        recon = np.broadcast_to(np.array([-0.1, 0.5, 1.1], dtype=np.float32).reshape(1, 3, 1, 1),
                                (1, 3, 512, 512))
        image = regen.vae_output_rgb(recon)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.getpixel((0, 0)), (0, 127, 255))
        with self.assertRaisesRegex(ValueError, "finite"):
            regen.vae_output_rgb(np.full((1, 3, 512, 512), np.nan))
