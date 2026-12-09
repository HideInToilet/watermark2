"""Offline coverage of production ancestry, phased checkpoints and the Imprint adapter."""

from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import torch
from torch.utils.checkpoint import checkpoint

from experiments.gateE_sdxl_dct128 import assets, carrier, cohorts, panel, protocol as p, run, runtime
from experiments.gateE_sdxl_dct128.checkpoints import Checkpoints, png_bytes, publish_json
from scripts.defense.run_published_imprint_full import official_update
from tools.repo_policy.policy import COMPUTE_POLICY


def frozen_queue():
    rows, uid = {}, 10_000_000
    for name, size in p.SPLITS.items():
        rows[name] = []
        for _ in range(size):
            digest = sha256(str(uid).encode()).hexdigest()
            rows[name].append({"uid": uid, "dataset": "COCO", "file_name": f"{uid:012d}.jpg",
                               "caption_id": uid, "prompt": f"synthetic scene{uid} fixture{uid}",
                               "sha256": digest, "dhash64": digest[:16],
                               "seed": cohorts.seed_for("generation", uid),
                               "sibling_seed": cohorts.seed_for("sibling", uid)})
            uid += 1
    gate_d = p.read(cohorts.gate_d_path())
    return {"preregistration": p.PREREGISTRATION, "preregistration_sha256": p.PROTOCOL_SHA,
            "inputs_sha256": {**gate_d["inputs_sha256"], "gate_d": p.GATE_D_SHA},
            "exclusions": {"seed_namespace_min": cohorts.SEED_NAMESPACE, "shared_ids": 0,
                           "shared_prompts": 0, "shared_hashes": 0, "shared_seeds": 0},
            "cohorts": rows, "confirm_blocks": cohorts.confirm_blocks(rows)}


def score(arm, uid, *, rejected=False):
    drift = {"ham_bits": 0, "cos_drift": 0.} if arm == p.DCT else {"ham_bits": 0}
    return {"raw_matches": 0 if rejected else p.RAW_MATCH_MIN, "index_hat": None if rejected else uid,
            "score": None if rejected or arm == p.BARE else .5,
            "drift": None if rejected or arm == p.BARE else drift,
            "Z1_all": None if rejected or arm == p.BARE else 9.,
            "Z1_shell": 9. if not rejected and arm == p.DCT else None}


class ConfirmationCLITests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enter(TemporaryDirectory())).resolve()
        self.queue = frozen_queue()
        self.queue_path = self.root / "queue.json"
        self.queue_sha = publish_json(self.queue_path, self.queue)
        self.digests = {name: sha256(name.encode()).hexdigest() for name in p.KEY_NAMES if name != "smoke2"}
        self.host_gpu = {"host": "249", "slot": 7, "uuid": COMPUTE_POLICY.hosts["249"].authorized_gpu_uuids[7],
                         "name": "test GPU", "total_mib": 24576}
        self.versions = {name: "fixture" for name in assets.DEPENDENCIES}
        self.upstream = {name: "a" * 64 for name in assets.UPSTREAM_FILES}
        self.asset_sha = "b" * 64
        self.parent = {"mode": "production", "protocol_sha256": p.PROTOCOL_SHA, "queue_sha256": self.queue_sha,
                       "asset_lock_sha256": self.asset_sha, "dtype": "bf16", "gpu": self.host_gpu,
                       "key_sha256": self.digests, "versions": self.versions,
                       "upstream_sha256": self.upstream, "code": run.code_fingerprint()}
        self.run_path = self.root / "run.json"
        self.run_sha = publish_json(self.run_path, self.parent)
        self.store = Checkpoints(self.root, self.run_sha)
        self.image = Image.new("RGB", (2, 2), "gray")
        self.enter(patch.object(runtime, "SIZE", self.image.size))
        self.trace = self.make_runtime()
        self.stage = PanelFixture(self.queue, self.store, self.digests, self.trace)
        self.cal_path = self.root / "calibration.json"
        self.cal_sha = publish_json(self.cal_path, self.stage.make_calibration())
        self.null_path = self.root / "null-summary.json"
        self.null_sha = publish_json(self.null_path, self.stage.make_null(self.cal_sha, self.parent))
        self.legacy = self.legacy_bytes()
        files = {row["file_name"]: (row["sha256"], int(row["dhash64"], 16))
                 for rows in self.queue["cohorts"].values() for row in rows}
        mocks = (
            patch.object(run, "writer_lock", return_value=nullcontext()),
            patch.object(run, "entropy_file", return_value=({name: b"fixture" for name in self.digests}, self.digests)),
            patch.object(run, "static_preflight", return_value=({}, None, np.ones((512, 128)), self.versions,
                                                               self.upstream)),
            patch.object(assets, "require_idle_gpu", return_value={**self.host_gpu, "preflight_used_mib": 0}),
            patch.object(assets, "output_path", return_value=self.root),
            patch.object(cohorts, "photo", side_effect=lambda path: files[path.name]),
            patch.object(runtime, "SDXLRuntime", return_value=self.trace),
            patch.object(carrier, "make_key", side_effect=lambda name, entropy: self.stage.writer.keys[name]),
            patch.object(carrier, "draft"),
            patch.object(carrier, "embed"),
            patch.object(carrier, "scrub_magnitude"),
            patch.object(panel, "distort", return_value=self.image),
            patch.object(panel.core, "binarize_sscd", return_value=np.ones((1, 128), dtype=np.uint8)),
            patch.object(panel.Panel, "rgb", return_value=self.image),
            patch.object(panel.Panel, "measure_image", side_effect=self.stage.measure_image),
            patch.dict(run.os.environ),
            patch.object(run.sys, "dont_write_bytecode", False),
        )
        for mock in mocks:
            self.enter(mock)

    def enter(self, context):
        stack = ExitStack()
        self.addCleanup(stack.close)
        return stack.enter_context(context)

    def legacy_bytes(self):
        paths = [self.run_path, self.cal_path, self.null_path, *sorted((self.root / "jobs").rglob("*.*"))]
        return {path: path.read_bytes() for path in paths}

    def make_runtime(self):
        fake = MagicMock()
        fake.metrics = []
        fake.generate.return_value = fake.regen.return_value = self.image
        fake.feature.side_effect = lambda arm, image: np.ones(128 if arm == p.APPD else 512)

        def imprint(source, cover, steps, *, inner_ckpt="on"):
            fake.metrics.append({"stage": f"imprint{steps}", "seconds": 0, "inner_checkpointing": inner_ckpt,
                                 "adam_updates": steps, "setup_seconds": 0, "adam_mean_seconds": 0,
                                 "allocated_mib": 2, "reserved_mib": 3})
            return {step: self.image for step in p.IMPRINT_UPDATES}

        fake.imprint.side_effect = imprint
        return fake

    def cli(self, command, *options, ok=True, with_null=True):
        args = [command, "--queue", str(self.queue_path), "--queue-sha", self.queue_sha,
                "--output", str(self.root), "--calibration-sha", self.cal_sha]
        if with_null:
            args.extend(("--null-summary", str(self.null_path), "--null-summary-sha", self.null_sha))
        if command == "run":
            args.extend(("--images", str(self.root), "--asset-lock", "assets.json",
                         "--asset-lock-sha", self.asset_sha, "--gpu", "7"))
        else:
            args.extend(("--run-sha", self.run_sha))
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = run.main([*args, *options])
        self.assertEqual(code, 0 if ok else 2, stderr.getvalue())
        return json.loads(stdout.getvalue() if ok else stderr.getvalue())

    def audit_imprint_jobs(self, mode="on"):
        return self.root / "confirmation" / f"confirm-imprint-{mode}" / "jobs"

    def test_frozen_parent_runs_both_phases_and_reuses_nested_rows_in_either_order(self):
        first = self.cli("run", "--phase", p.CONFIRM_IMPRINT, "--imprint-per-block", "2")
        self.assertEqual(set(first["rows_per_block"].values()), {2})
        self.assertEqual(self.trace.imprint.call_count, 8 * 3 * 2)
        self.trace.regen.assert_not_called()
        self.assertFalse(any(call.kwargs.get("reprompt") for call in self.trace.generate.call_args_list))
        audited = self.cli("audit", "--phase", p.CONFIRM_IMPRINT, "--imprint-per-block", "2")
        self.assert_scope(audited["confirm_imprint"], 2, p.IMPRINT_CONDITIONS)
        self.assertEqual(audited["confirm_core"]["status"], "NOT_REQUESTED")
        self.assertEqual(audited["null200"][p.BARE]["any_key"]["n_images"], 200)

        paths = sorted(self.audit_imprint_jobs().rglob("*.json"))
        original = {path: path.read_bytes() for path in paths}
        second = self.cli("run", "--phase", p.CONFIRM_IMPRINT, "--imprint-per-block", "3")
        self.assertEqual(first["phases"][p.CONFIRM_IMPRINT]["phase_sha256"],
                         second["phases"][p.CONFIRM_IMPRINT]["phase_sha256"])
        self.assertEqual(self.trace.imprint.call_count, 12 * 3 * 2)
        self.assertEqual({path: path.read_bytes() for path in paths}, original)
        self.cli("run", "--phase", p.CONFIRM_IMPRINT, "--imprint-per-block", "2")
        self.assertEqual(self.trace.imprint.call_count, 12 * 3 * 2)

        self.cli("run", "--phase", p.CONFIRM_CORE)
        self.assertEqual(self.trace.imprint.call_count, 12 * 3 * 2)
        self.assertEqual(self.trace.regen.call_count, 32 * 3)
        self.assertEqual(sum(call.kwargs.get("reprompt", False) for call in self.trace.generate.call_args_list), 32 * 3)
        core = self.cli("audit", "--phase", p.CONFIRM_CORE)
        self.assert_scope(core["confirm_core"], 8, p.CORE_CONDITIONS)
        self.assertEqual(core["confirm_imprint"]["status"], "NOT_REQUESTED")
        both = self.cli("audit", "--imprint-per-block", "3")
        self.assert_scope(both["confirm_core"], 8, p.CORE_CONDITIONS)
        self.assert_scope(both["confirm_imprint"], 3, p.IMPRINT_CONDITIONS)
        self.assertNotIn("confirm32", both)
        self.assertIn("Incomplete", self.cli("audit", "--imprint-per-block", "4", ok=False)["error"])
        core_only_count = self.trace.generate.call_count
        self.cli("run", "--phase", p.CONFIRM_IMPRINT)
        self.assertEqual(self.trace.generate.call_count, core_only_count + (32 - 12))
        self.assertEqual(self.trace.imprint.call_count, 32 * 3 * 2)
        complete = self.cli("audit")
        self.assert_scope(complete["confirm_imprint"], 8, p.IMPRINT_CONDITIONS)
        self.assertEqual(set(complete["confirm32"]), set(p.CONDITIONS))
        self.assertEqual(self.legacy_bytes(), self.legacy)

    def assert_scope(self, scope, per_block, conditions):
        self.assertEqual(scope["status"], "COMPLETE")
        self.assertEqual(scope["n_images"], 4 * per_block)
        self.assertEqual(scope["rows_per_block"], [per_block] * 4)
        self.assertEqual(set(scope["conditions"]), set(conditions))
        for outcome in scope["conditions"].values():
            self.assertEqual(set(outcome["rates"]), set(p.ARMS))
            self.assertTrue(all(rate["n"] == 4 * per_block for rate in outcome["rates"].values()))
            self.assertTrue(all(pair["n"] == 4 * per_block for pair in outcome["paired"].values()))

    def test_core_only_then_explicit_imprint_and_independent_mode(self):
        self.cli("run", "--phase", p.CONFIRM_CORE)
        self.trace.imprint.assert_not_called()
        self.assert_scope(self.cli("audit", "--phase", p.CONFIRM_CORE)["confirm_core"], 8, p.CORE_CONDITIONS)
        null_row = self.store.path(f"null200/{self.queue['cohorts']['null200'][0]['uid']}")
        null_row.unlink()
        partial = self.cli("audit", "--phase", p.CONFIRM_CORE, with_null=False)
        self.assertEqual(partial["null200"], {"status": "INCOMPLETE", "observed_images": 199})
        self.assertEqual(partial["confirm_imprint"]["status"], "NOT_REQUESTED")
        self.assertIn("Incomplete checkpoint", self.cli("audit", "--phase", p.CONFIRM_CORE, ok=False)["error"])
        null_row.write_bytes(self.legacy[null_row])
        self.assertIn("Missing confirmation lineage", self.cli("audit", ok=False)["error"])
        self.cli("run", "--phase", p.CONFIRM_IMPRINT, "--imprint-per-block", "1", "--imprint-inner-ckpt", "off")
        args = ("--phase", p.CONFIRM_IMPRINT, "--imprint-per-block", "1", "--imprint-inner-ckpt")
        report = self.cli("audit", *args, "off")
        self.assert_scope(report["confirm_imprint"], 1, p.IMPRINT_CONDITIONS)
        self.assertEqual(report["confirm_imprint"]["imprint_inner_ckpt"], "off")
        self.assertTrue(all(call.args[2] == 151 and call.kwargs == {"inner_ckpt": "off"}
                            for call in self.trace.imprint.call_args_list))
        self.assertIn("Missing confirmation lineage", self.cli("audit", *args, "on", ok=False)["error"])
        self.cli("run", "--phase", "confirm", "--block", "0")
        self.assertEqual(self.trace.imprint.call_count, (4 + 8) * 3 * 2)
        self.assertEqual(self.trace.imprint.call_args.kwargs, {"inner_ckpt": "on"})

    def test_old_full_audit_replays_legacy_confirmation_custody(self):
        for block in range(p.BLOCKS):
            self.stage.writer.confirm(block, self.stage.calibration, self.cal_sha)
        report = self.cli("audit")
        self.assert_scope(report["confirm_core"], 8, p.CORE_CONDITIONS)
        self.assert_scope(report["confirm_imprint"], 8, p.IMPRINT_CONDITIONS)
        self.assertEqual(set(report["confirm32"]), set(p.CONDITIONS))
        uid = self.queue["confirm_blocks"][3]["pairs"][7]["uid"]
        self.store.path(f"block_3/{uid}/{p.APPD}/cross_imprint").unlink()
        self.assertIn("Incomplete checkpoint", self.cli("audit", ok=False)["error"])

    def test_malformed_parent_inputs_fail_before_runtime(self):
        core = ("--phase", p.CONFIRM_CORE)
        original_sha = self.run_sha
        changed = {**self.parent, "code": {**self.parent["code"], "tools/repo_policy/policy.py": "0" * 64}}
        self.run_path.unlink()
        self.run_sha = publish_json(self.run_path, changed)
        self.assertIn("Foreign SDXL production run", self.cli("audit", *core, ok=False)["error"])
        # Re-pin the calibration to the changed parent so the run fingerprint, rather than the calibration,
        # is the reason execution refuses the input.
        self.cal_path.unlink()
        self.cal_sha = publish_json(self.cal_path, {**self.stage.calibration, "provenance":
                                   {"run_sha256": self.run_sha, "protocol_sha256": p.PROTOCOL_SHA}})
        self.assertIn("Run provenance changed", self.cli("run", *core, ok=False)["error"])
        self.run_path.write_bytes(self.legacy[self.run_path])
        self.cal_path.write_bytes(self.legacy[self.cal_path])
        self.run_sha, self.cal_sha = original_sha, run.file_sha256(self.cal_path)

        row = self.queue["cohorts"]["cal24"][0]
        path = self.store.path(f"cal24/{row['uid']}/{p.DCT}/clean")
        doc = p.read(path)
        doc["data"]["outcome"]["stats"]["score"] = .6
        path.write_text(json.dumps(doc), encoding="utf-8")
        self.assertIn("Corrupt or foreign checkpoint", self.cli("run", *core, ok=False)["error"])
        path.write_bytes(self.legacy[path])
        path = self.store.path(f"null200/{self.queue['cohorts']['null200'][0]['uid']}")
        doc = p.read(path)
        doc["identity"]["calibration_sha256"] = "0" * 64
        path.write_text(json.dumps(doc), encoding="utf-8")
        self.assertIn("Corrupt or foreign checkpoint", self.cli("run", *core, ok=False)["error"])
        path.write_bytes(self.legacy[path])

        summary = p.read(self.null_path)
        summary["fpr"][p.BARE]["any_key"]["n_images"] = 199
        self.null_path.unlink()
        self.null_sha = publish_json(self.null_path, summary)
        self.assertIn("summary differs", self.cli("run", *core, ok=False)["error"])
        self.trace.generate.assert_not_called()

    def test_audit_rejects_changed_scope_files_and_summary(self):
        phase = ("--phase", p.CONFIRM_IMPRINT, "--imprint-per-block", "1")
        self.cli("run", *phase)
        self.assertIn("SDXL queue: SHA-256 mismatch",
                      self.cli("audit", *phase, "--queue-sha", "0" * 64, ok=False)["error"])
        jobs = self.audit_imprint_jobs()
        case = jobs / "block_0" / str(self.queue["confirm_blocks"][0]["pairs"][0]["uid"])
        summary = case / "summary.json"
        saved = summary.read_bytes()
        doc = p.read(summary)
        doc["data"]["row_sha256"] = "0" * 64
        doc["data_sha256"] = run.config_sha256(doc["data"])
        summary.write_text(json.dumps(doc), encoding="utf-8")
        self.assertIn("summary differs", self.cli("audit", *phase, ok=False)["error"])
        summary.write_bytes(saved)
        checkpoint_path = case / p.BARE / "cross_imprint.json"
        original = checkpoint_path.read_bytes()
        doc = p.read(checkpoint_path)
        doc["data"]["outcome"]["150"]["image_sha256"] = "0" * 64
        doc["data_sha256"] = run.config_sha256(doc["data"])
        checkpoint_path.write_text(json.dumps(doc), encoding="utf-8")
        self.assertIn("summary differs", self.cli("audit", *phase, ok=False)["error"])
        checkpoint_path.write_bytes(original)
        extra = jobs / "block_0" / "outside" / "summary.json"
        extra.parent.mkdir()
        extra.write_bytes(saved)
        self.assertIn("outside the frozen", self.cli("audit", *phase, ok=False)["error"])
        extra.unlink()
        scope = jobs.parent / "phase.json"
        doc = p.read(scope)
        doc["selection"] = "last-k-per-block"
        scope.write_text(json.dumps(doc), encoding="utf-8")
        self.assertIn("lineage changed", self.cli("audit", *phase, ok=False)["error"])
        for count in (0, 9, True):
            with self.assertRaisesRegex(ValueError, "samples per block"):
                p.validate_per_block(count)


class PanelFixture:
    def __init__(self, queue, store, digests, fake):
        self.cohorts, self.store, self.digests = queue["cohorts"], store, digests
        self.writer = panel.Panel(queue, None, store, digests, runtime=fake,
                                  keys={name: MagicMock() for name in digests}, projection=np.ones((512, 128)))
        for key in self.writer.keys.values():
            key.encode_signs.return_value = (None, None, None)
        self.checkpoint_metrics = {"seconds": 0, "stages": []}
        self.image_digest = sha256(png_bytes(fake.generate.return_value)).hexdigest()

    def release(self, case, arm):
        name = f"{case.prefix}/{arm}/release"
        appd_draft = self.image_digest if arm == p.APPD else None
        self.store.path(name, ".png").parent.mkdir(parents=True, exist_ok=True)
        self.store.path(name, ".png").write_bytes(png_bytes(self.writer.runtime.generate.return_value))
        self.store.save(name, {**self.writer.identity(case), "arm": arm, "appd_draft_sha256": appd_draft},
                        {"sha256": self.image_digest, "metrics": self.checkpoint_metrics})

    def make_calibration(self):
        weights = [.5 / 65] * 128
        pc = {arm: score(arm, 0)["drift"] for arm in p.DRIFTS}
        for row in self.cohorts["aux_pc_100"]:
            prefix = f"aux_pc_100/{row['uid']}"
            self.store.path(f"{prefix}/native", ".png").parent.mkdir(parents=True, exist_ok=True)
            self.store.path(f"{prefix}/native", ".png").write_bytes(png_bytes(self.writer.runtime.generate.return_value))
            self.store.save(f"{prefix}/native", {"source": row},
                            {"sha256": self.image_digest, "metrics": self.checkpoint_metrics})
            self.store.save(f"{prefix}/pc", {"source": row, "native_sha256": self.image_digest},
                            {"outcome": pc, "metrics": self.checkpoint_metrics})
        for row in self.cohorts["aux_appd_64"]:
            case = panel.Case("aux_appd_64", row)
            for arm in (p.BARE, p.APPD):
                self.release(case, arm)
            self.store.save(f"{case.prefix}/weights", {**self.writer.identity(case),
                            "draft_sha256": self.image_digest, "release_sha256": self.image_digest},
                            {"outcome": {"draft_bits": [0] * 128, "release_bits": [0] * 128},
                             "metrics": self.checkpoint_metrics})
        clean = {arm: [] for arm in p.ARMS}
        for row in self.cohorts["cal24"]:
            case = panel.Case("cal24", row)
            for arm in p.ARMS:
                self.release(case, arm)
                stat = score(arm, case.uid)
                clean[arm].append(stat)
                self.store.save(f"{case.prefix}/{arm}/clean", {**self.writer.identity(case), "arm": arm,
                                "release_sha256": self.image_digest, "weights": weights},
                                {"outcome": {"image_sha256": self.image_digest, "stats": stat},
                                 "metrics": self.checkpoint_metrics})
        self.calibration = p.freeze_calibration(clean, {arm: [pc[arm]] * p.SPLITS["aux_pc_100"] for arm in pc}, weights,
                            {"run_sha256": self.store.run_sha, "protocol_sha256": p.PROTOCOL_SHA})
        return self.calibration

    def make_null(self, cal_sha, parent):
        keys = {name: digest for name, digest in self.digests.items() if name.startswith("block_")}
        for row in self.cohorts["null200"]:
            self.store.save(f"null200/{row['uid']}", {"row": row, "calibration_sha256": cal_sha, "keys": keys},
                            {"outcome": {"trials": {name: {arm: score(arm, None, rejected=True) for arm in p.ARMS}
                                                    for name in keys},
                                         "pc_drift": {arm: score(arm, 0)["drift"] for arm in p.DRIFTS}},
                             "metrics": self.checkpoint_metrics})
        reader = panel.Panel({"cohorts": self.cohorts}, None, self.store, self.digests)
        fpr = panel.summarize_null(reader.null(self.calibration, cal_sha), self.cohorts["null200"])
        return {"status": "NULL_COMPLETE", "fpr": fpr, "run_sha256": self.store.run_sha,
                "gpu": {**parent["gpu"], "preflight_used_mib": 0}, "versions": parent["versions"]}

    def measure_image(self, image, arm, case, condition, weights, **kwargs):
        return {"image_sha256": sha256(png_bytes(image)).hexdigest(), "stats": score(arm, case.uid)}


class ImprintAdapterTests(unittest.TestCase):
    def test_reference_cover_and_inversion_receive_same_vae_range(self):
        pixels = Image.fromarray(np.array([[[0, 127, 255], [255, 0, 127]]], dtype=np.uint8))
        worker = runtime.SDXLRuntime.__new__(runtime.SDXLRuntime)
        worker.torch = torch
        vae = MagicMock()
        vae.encode.side_effect = lambda image: SimpleNamespace(latent_dist=SimpleNamespace(mean=image))
        vae.config.scaling_factor = 1
        worker.float_vae = lambda: nullcontext(vae)
        with patch.object(runtime, "rgb1024", return_value=pixels), patch.object(torch.Tensor, "cuda", lambda x: x):
            cover = worker.encode_image(pixels)
            reference = worker.encode_image(pixels, reference=True)
        torch.testing.assert_close(reference, cover)
        self.assertEqual((float(reference.min()), float(reference.max())), (-1., 1.))

    def fake_runtime(self, update):
        worker = runtime.SDXLRuntime.__new__(runtime.SDXLRuntime)
        worker.torch, worker.dtype, worker.update = torch, torch.float32, update
        worker.metrics = []
        worker.clean_cuda = MagicMock()
        worker.encode_image = lambda value, **kwargs: torch.tensor([value], dtype=torch.float32)
        worker.decode_image = lambda value: value.clone()
        worker.encode_empty_prompt = lambda: (None, None)
        worker.inverse = MagicMock()
        worker.inverse.timesteps = tuple(range(p.STEPS))
        worker.inverse.scale_model_input.side_effect = lambda current, step: current
        worker.inverse.step.side_effect = lambda noise, step, value, **kwargs: (value - noise,)

        class UNet:
            def __init__(self):
                self.dropout = SimpleNamespace(training=False)
                self.blocks = [SimpleNamespace(gradient_checkpointing=True, training=False), SimpleNamespace(
                    gradient_checkpointing=False, training=False, _gradient_checkpointing_func="original")]
                self.cpu = MagicMock()
                self.cuda = MagicMock()
                self.modes = set()

            def modules(self):
                return [self, *self.blocks, self.dropout]

            def enable_gradient_checkpointing(self):
                for block in self.blocks:
                    block.gradient_checkpointing = True
                    block._gradient_checkpointing_func = "enabled"

            def disable_gradient_checkpointing(self):
                for block in self.blocks:
                    block.gradient_checkpointing = False
                    block._gradient_checkpointing_func = None

            def __call__(self, current, timestep, **kwargs):
                if torch.is_grad_enabled():
                    self.modes.add(tuple(block.training and block.gradient_checkpointing for block in self.blocks))
                if self.blocks[0].training and self.blocks[0].gradient_checkpointing and torch.is_grad_enabled():
                    return (checkpoint(lambda x: x.square() * .0001, current, use_reentrant=False),)
                return (current.square() * .0001,)

        worker.pipe = SimpleNamespace(unet=UNet())
        return worker

    def test_off_and_on_preserve_adam_and_outer_ddim_checkpointing(self):
        source = """for step in range(151):
    optim.zero_grad()
    inverted_latent = diffpipe(z0, "", guidance_scale=1.)
    l = torch.nn.functional.mse_loss(inverted_latent, zT_retrieved.detach())
    l.backward()
    optim.step()
    if step == 149:
        pass
"""
        with TemporaryDirectory() as tmp:
            Path(tmp, "run_imprint_forgery.py").write_text(source, encoding="utf-8")
            update = official_update(Path(tmp))
        outputs = []
        for mode in ("off", "on"):
            worker = self.fake_runtime(update)
            clock = iter(range(50))
            with (patch.object(torch.cuda, "synchronize") as sync,
                  patch.object(torch.cuda, "reset_peak_memory_stats") as reset,
                  patch.object(torch.cuda, "max_memory_allocated", return_value=2**20),
                  patch.object(torch.cuda, "max_memory_reserved", return_value=2**21),
                  patch.object(runtime.time, "perf_counter", side_effect=lambda: next(clock)),
                  patch("torch.utils.checkpoint.checkpoint", wraps=checkpoint) as outer):
                outputs.append(worker.imprint(1., 0.1, 5, inner_ckpt=mode))
            self.assertEqual(set(outputs[-1]), {4, 5})
            self.assertEqual(outer.call_count, 5 * 50)
            self.assertTrue(all(call.kwargs == {"use_reentrant": False} for call in outer.call_args_list))
            self.assertEqual(worker.inverse.set_timesteps.call_count, 6)
            self.assertTrue(all(call.args == (50,) for call in worker.inverse.set_timesteps.call_args_list))
            self.assertEqual(worker.pipe.unet.modes, {(mode == "on",) * 2})
            self.assert_restored(worker)
            self.assertEqual(sync.call_count, 14)
            reset.assert_called_once()
            metrics = worker.metrics[0].copy()
            losses = metrics.pop("loss_by_step")
            self.assertEqual(len(losses), 5)
            self.assertTrue(all(a > b for a, b in zip(losses, losses[1:])))
            self.assertEqual(metrics, {"stage": "imprint5", "seconds": 13,
                             "setup_seconds": 1, "adam_updates": 5, "adam_mean_seconds": 1,
                             "allocated_mib": 1, "reserved_mib": 2, "inner_checkpointing": mode})
        for step in (4, 5):
            self.assertTrue(torch.equal(outputs[0][step], outputs[1][step]))

    def assert_restored(self, worker):
        first, second = worker.pipe.unet.blocks
        self.assertTrue(first.gradient_checkpointing)
        self.assertFalse(first.training)
        self.assertFalse(hasattr(first, "_gradient_checkpointing_func"))
        self.assertFalse(second.gradient_checkpointing)
        self.assertFalse(second.training)
        self.assertFalse(worker.pipe.unet.dropout.training)
        self.assertEqual(second._gradient_checkpointing_func, "original")
        worker.pipe.unet.cpu.assert_called_once()

    def test_scope_and_cuda_custody_restore_after_failure(self):
        for mode in ("off", "on"):
            with self.subTest(mode=mode):
                worker = self.fake_runtime(compile("raise RuntimeError('test update failed')", "<test>", "exec"))
                with (patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "reset_peak_memory_stats"),
                      self.assertRaisesRegex(RuntimeError, "test update failed")):
                    worker.imprint(1., 0.1, 5, inner_ckpt=mode)
                self.assert_restored(worker)
                self.assertEqual(worker.metrics, [])
