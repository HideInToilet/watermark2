from contextlib import ExitStack, contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import ast
import hashlib
import json
import sys

from PIL import Image


HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import stageC2_pgd_pc as c2
import summarize_gateC as gate


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def write_bytes(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def png_bytes():
    with BytesIO() as stream:
        Image.new("RGB", (4, 4), color=(30, 60, 90)).save(stream, format="PNG")
        return stream.getvalue()


def sources_and_splits(*, integer_uids=False):
    sources, blocks = [], []
    for bid in range(5):
        indices = list(range(bid * 20, (bid + 1) * 20))
        blocks.append({"block_id": bid, "indices": indices})
        sources.extend({"uid": i if integer_uids else f"source-{i}", "dataset": "COCO" if p < 10 else "SDP"}
                       for p, i in enumerate(indices))
    if integer_uids:
        sources.extend({"uid": i, "dataset": "COCO"} for i in range(100, 200))
    return {"sources": sources}, {"confirm100_blocks": blocks}


class SyntheticGate:
    def __init__(self, root, *, integer_uids=False):
        self.root = root
        self.integer_uids = integer_uids
        self.c1 = root / "stageC1_confirm100"
        self.c2 = root / "stageC2_pgd_pc"
        self.confirm = self.c1 / "confirm100"
        self.logs = root / "logs"
        self.c3 = root / "stageC3_null2000/null2000_rgb_audit.json"
        self.manifest = root / "gateC_manifest_v1.json"
        self.protocol = root / "protocol.json"
        self.frozen_dir = root / "archived_freeze"
        self.png = png_bytes()
        self.png_sha = hashlib.sha256(self.png).hexdigest()
        self.n_ledgers, self.n_fidelity = 0, 0
        self.init_frozen_files()
        self.init_c1()
        self.init_c2()
        self.init_c3()

    def init_frozen_files(self):
        protocol, splits = sources_and_splits(integer_uids=self.integer_uids)
        write_json(self.protocol, protocol)
        cal = read_json(HERE / "stageC1_frozen/cal50_frozen_thresholds.json")
        manifest = {
            "splits": splits,
            "public_projections": {k: cal[k] for k in ("Q64_sha256", "Q128_sha256")},
            "null_2000_disjoint": [
                {"file_name": f"{i}.jpg", "image_id": i, "file_sha256": hashlib.sha256(str(i).encode()).hexdigest()}
                for i in range(2000)
            ],
        }
        write_json(self.manifest, manifest)
        manifest_sha = c2.file_sha256(self.manifest)
        aux = read_json(HERE / "stageC1_frozen/tripwire_appD_aux_fit.json")
        aux["manifest_sha256"] = manifest_sha
        aux_path = self.c1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json"
        write_json(aux_path, aux)
        cal.update(manifest_sha256=manifest_sha, aux_fit_sha256=c2.file_sha256(aux_path))
        self.cal_path = self.c1 / "cal50_frozen_thresholds.json"
        write_json(self.cal_path, cal)
        cohort_path = self.confirm / "expected_imprint_cohort.json"
        write_json(cohort_path, gate.expected_cohort(manifest_sha, c2.file_sha256(self.cal_path)))
        for path in (aux_path, self.cal_path, cohort_path):
            write_bytes(self.frozen_dir / path.name, path.read_bytes())
        self.frozen = {
            "manifest_sha256": manifest_sha, "cal_sha256": c2.file_sha256(self.cal_path),
            "cohort_sha256": c2.file_sha256(cohort_path), "aux_fit_sha256": c2.file_sha256(aux_path),
            "protocol_sha256": c2.file_sha256(self.protocol),
        }
        self.key_sha = {}
        for b in range(5):
            path = self.c1 / f"keys/confirm_block_{b}.pkl"
            write_bytes(path, f"synthetic key {b}".encode())
            self.key_sha[str(b)] = c2.file_sha256(path)
        for marker in ("GPU2_ALL_DONE", "GPU3_ALL_DONE"):
            write_bytes(self.logs / marker, b"")

    def arm_path(self, bid, arm):
        return self.confirm / f"block_{bid}/arms/{arm}"

    def ledger(self, bid, arm, condition="clean", track=gate.PLAIN):
        subdir = "imprint_live" if "_imprint_s" in condition else "eval_core"
        return self.arm_path(bid, arm) / subdir / f"{condition}__{track}.json"

    def identity(self, bid, pos):
        index = bid * 20 + pos
        return {"block_id": bid, "pos": pos, "source_uid": index if self.integer_uids else f"source-{index}",
                "dataset": "COCO" if pos < 10 else "SDP"}

    def init_c1(self):
        for arm in gate.ARM_CONFIG:
            self.create_arm_blocks(arm, range(2) if arm == gate.FULL else range(5))
        self.create_arm_blocks(gate.FULL, range(2, 5))

    def create_arm_blocks(self, arm, blocks):
        for bid in blocks:
            path = self.arm_path(bid, arm)
            provenance = {k: self.frozen[k] for k in ("cal_sha256", "manifest_sha256")}
            provenance.update(key_sha256=self.key_sha[str(bid)], arm_config_sha256=gate.ARM_CONFIG[arm])
            self.create_prep(path, arm, bid)
            if arm in gate.IMPRINT_ARMS:
                self.create_fidelity(path, arm, bid, provenance)
            for _, cond, track, positions in gate.ledger_schedule(arm):
                prov = dict(provenance)
                if "_imprint_s" in cond:
                    prov.update(images_sha256=gate.ordered_image_digest([self.png_sha] * len(positions)),
                                pos_list=positions, opt_precision="bf16_channels_last_reentrant_tail2_lr001")
                else:
                    prov["rel_images_sha256"] = gate.ordered_image_digest([self.png_sha] * 20)
                verdict_rows = [self.c1_row(arm, bid, p, cond) for p in positions]
                obj = {
                    "arm": arm, "block_id": bid, "condition": cond, "track": track,
                    "key_id": f"confirm_block_{bid}", "pos_list": positions, "n_expected": len(positions),
                    "n_rows": len(positions), "provenance": prov, "rows": verdict_rows,
                }
                write_json(self.ledger(bid, arm, cond, track), obj)
                self.n_ledgers += 1

    def create_prep(self, path, arm, bid):
        prep = []
        for pos in range(20):
            row = self.identity(bid, pos)
            row.pop("block_id")
            prep.append({**row, "png_sha256": self.png_sha, "cos_z": 1.0, "energy_l2_sq": 0.0,
                         "ll_leak_frac": 0.0, "lpips_p12": 0.0, "sscd_p12": 1.0, "fallback": False})
            write_bytes(path / f"images/{pos:02d}.png", self.png)
        write_json(path / "prep_meta.json", {"arm": arm, "block_id": bid, "n": 20, "rows": prep})

    def create_fidelity(self, path, arm, bid, provenance):
        positions = gate.IMPRINT_ARMS[arm]
        for stratum in gate.STRATA:
            dest = path / "imprint_live" / stratum
            rows = []
            for pos in positions:
                row = self.identity(bid, pos)
                row.pop("block_id")
                for tag in gate.TAGS:
                    write_bytes(dest / f"{pos:02d}_{tag}.png", self.png)
                    row.update({f"sha256_{tag}": self.png_sha, f"psnr_{tag}": 31.0,
                                f"lpips_{tag}": 0.08, f"post_loss_{tag}": 0.001})
                rows.append(row)
            write_json(dest / "imprint_fidelity.json", {
                "arm": arm, "block_id": bid, "stratum": stratum, "pos_list": positions,
                "n_samples": len(positions), "rows": rows,
                "provenance": {**provenance, "pos_list": positions,
                               "opt_precision": "bf16_channels_last_reentrant_tail2_lr001"},
            })
            self.n_fidelity += 1

    def c1_row(self, arm, bid, pos, cond):
        sign = pos != 19
        native = arm.startswith("native_gspp")
        bare = "Watermarked" if sign else "Unwatermarked"
        verdict = "Forged" if sign and arm == gate.ADJ and cond.startswith("sibling_imprint") else bare
        registry = {"reg_q99": bare, "reg_q999": bare}
        primary = registry if native and sign else {"t94": verdict, "t90": verdict}
        if arm == gate.APP_D:
            primary["t995_aux"] = verdict
        return {
            **self.identity(bid, pos), "sign_detected": sign, "bare_gspp_verdict": bare,
            "exact_idx": sign, "wrong_idx": False, "prc_word_exact": sign, "slot_sync_exact": sign and not native,
            "ecc_decoded": sign and not native, "ecc_exact": sign and not native, "ecc_wrong": False,
            "ref_tampered": False, "veto_triggered": False,
            "Z1_all": None, "Z2_all": None, "T_orig": None, "snr_hat": None,
            "score_primary_raw": None, "score_sym_raw": None, "registry_score": None,
            "verdicts_primary": primary, "verdicts_sym": registry if native and sign else {"t94": verdict, "t90": verdict},
            "verdicts_registry": registry,
        }

    def init_c2(self):
        metadata = {
            "pipeline_class": "StableDiffusionImg2ImgPipeline", "scheduler_class": "DPMSolverMultistepScheduler",
            "solver_order": 1, "num_inference_steps_total": 200, "strength": 0.05,
            "n_denoising_steps": 10, "guidance_scale": 1.0, "prompt": "",
            "vae_encode_mode": "posterior_sample_seeded_via_img2img_prepare_latents",
            "timesteps": list(range(50, 0, -5)), "init_timestep": 50, "signal_scale_init": 0.8,
            "noise_std_init": 0.6, "alpha_cumprod_init": 0.64,
        }
        pc_path = self.c2 / "pc_disjoint_cal100.json"
        write_json(pc_path, {
            "purifier_metadata": metadata, "n_disjoint_clean": 100,
            "provenance": {
                **self.frozen, "code_sha256": {k: self.png_sha for k in ("c2", "c1", "core")},
                "hash_implementations": {"sscd": {"sscd.pt": self.png_sha}, "dinov2_128": {"dino": self.png_sha}},
            },
            "sscd_cos_drift_q99": 0.1, "sscd_cos_drift_max": 0.2, "sscd_q64_ham_q99": 5,
            "sscd_q64_ham_max": 6, "sscd_q128_ham_q99": 10, "sscd_q128_ham_max": 11,
            "dinov2_128_ham_q99": 12, "dinov2_128_ham_max": 13,
            "aux_cal_realized_or_alarm_q64": 1, "aux_cal_realized_or_alarm_q128": 1,
            "aux_cal_realized_alarm_dino": 1,
        })
        for arm in c2.C2_ARMS:
            coco = [p for p in gate.IMPRINT_ARMS[arm] if p < 10]
            tau_ham = {gate.ADJ: 5, gate.DCT: 10, gate.APP_D: 12}[arm]
            rows = []
            for b in range(5):
                for pos in coco:
                    feature = {"ham_bits": 0} if arm == gate.APP_D else {"ham_bits": 0, "cos_drift": 0.0}
                    rows.append(c2.pc_row(self.identity(b, pos), feature, tau_ham, 0.1, lambda: {
                        "verdicts_primary": {"t94": "Watermarked"}, "sign_detected": True, "ecc_decoded": True,
                        "index_hat": pos, "gs_raw_match": 5000, "veto_triggered": False,
                    }))
            eps_panels = {}
            for eps in c2.C2_BUDGETS:
                adv_rows = []
                for row in rows:
                    path = self.c2 / f"released/{arm}/eps_{eps}/b{row['block_id']}_k{row['pos']:02d}.png"
                    adv = {**row, "linf_255": 0, "release_sha256": self.png_sha, "imprint_sha256": self.png_sha,
                           "adversarial_sha256": self.png_sha, "target_hamming_before": 8, "target_hamming_after": 2}
                    write_bytes(path, self.png)
                    prov = {k: adv[k] for k in ("block_id", "pos", "source_uid", "dataset",
                                                "release_sha256", "imprint_sha256")}
                    write_json(path.with_suffix(".json"), {"provenance": {
                        **prov, "pgd_config_sha256": self.png_sha, "target_sha256": self.png_sha, "eps_255": eps,
                    }, "png_sha256": self.png_sha})
                    adv_rows.append(adv)
                eps_panels[str(eps)] = c2.cohort_accounting(adv_rows)
            write_json(self.c2 / f"pgd_pc_{arm}_released.json", {
                "schema_version": 1, "status": "COMPLETE", "arm": arm, "target_mode": "released",
                **self.frozen, "key_sha256": self.key_sha, "arm_config_sha256": gate.ARM_CONFIG[arm],
                "pc_cal_sha256": c2.file_sha256(pc_path), "pgd_config_sha256": self.png_sha,
                "purifier_metadata": metadata, "tau_pc_ham": tau_ham, "tau_pc_cos": 0.1,
                "n_coco_confirm": len(rows), "expected_n_coco": len(rows),
                "coco_positions_by_block": {str(b): coco for b in range(5)},
                "genuine_pc_audit": {cond: c2.cohort_accounting(rows) for cond in c2.PC_CONDITIONS},
                "eps": eps_panels,
            })

    def init_c3(self):
        archived = read_json(HERE / "stageC3_results/null2000_rgb_audit.json")
        archived.update(
            manifest_sha256=self.frozen["manifest_sha256"], cal_sha256=self.frozen["cal_sha256"],
            saved_confirmation_key_sha256={f"confirm_block_{b}": value for b, value in self.key_sha.items()},
        )
        write_json(self.c3, archived)

    def reconcile(self, scope="full", **kwargs):
        return gate.reconcile(self.c1, self.manifest, self.protocol, logs_dir=self.logs, c2_dir=self.c2,
                              c3_path=self.c3, scope=scope, frozen_dir=self.frozen_dir, **kwargs)


@contextmanager
def altered(path, update=None, *, contents=None):
    original = path.read_bytes()
    try:
        if update is not None:
            obj = json.loads(original)
            update(obj)
            write_json(path, obj)
        elif contents is not None:
            path.write_bytes(contents)
        else:
            path.unlink()
        yield
    finally:
        path.write_bytes(original)


class TestGateCReconciler(TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.fixture = SyntheticGate(Path(temp.name))

    def assert_blocked(self, report):
        self.assertEqual(report["status"], "BLOCKED_BY_AUDIT")
        self.assertEqual(report["primary_endpoint_decision"], {"status": "BLOCKED_BY_AUDIT"})
        self.assertNotIn("superiority_pass", json.dumps(report))
        self.assertNotIn("paired_tests", report)

    def test_full_end_to_end_with_split_tripwire(self):
        self.assertEqual((self.fixture.n_ledgers, self.fixture.n_fidelity), (915, 50))
        report = self.fixture.reconcile()
        self.assertEqual(report["diagnostics"], [])
        self.assertEqual(report["status"], "AUDIT_PASSED")
        result = report["primary_endpoint_decision"]
        self.assertTrue(result["sibling_superiority_pass"])
        self.assertTrue(result["clean_vae100_noninferiority_minus5pp_pass"])
        a = report["arms"]["native_gspp_spatial"]
        self.assertIn("core_plain_registry_q99", a)
        self.assertIn("core_plain_registry_q999", a)
        self.assertIn("core_plain_bare_gspp_sign", a)
        self.assertNotIn("core_plain_t94", a)
        self.assertIn("core_vae100_appD_aux_t995", report["arms"][gate.APP_D])
        self.assertIn("conditional on the five", report["metadata"]["bootstrap"])
        effect = report["paired_tests"][result["primary_contrast"]]
        self.assertEqual(len(effect["by_block"]), 5)
        self.assertEqual(effect["a0_b1"], 95)
        self.assertEqual(effect["by_dataset"]["COCO"]["a0_b1"], 50)
        self.assertEqual(effect["block_sign_test"]["two_sided_p"], 0.0625)
        nested = report["paired_tests"][f"{gate.ADJ}__vs__{gate.FULL}__sibling_imprint_s150__{gate.PLAIN}"]
        self.assertEqual(nested["n"], 40)
        self.assertEqual(report["arms"][gate.FULL]["imprint_fidelity"]["cross_imprint"]["s150"]["n"], 40)
        self.assertEqual(report["stage_c2"]["arms"][gate.ADJ]["eps"]["2"]["matched_coco20"]["n"], 20)
        self.assertEqual(report["stage_c3"]["n_nulls"], 2000)

    def test_seal_checked_before_any_artifact_is_read(self):
        with altered(self.fixture.logs / "GPU3_ALL_DONE"), mock.patch.object(gate.Audit, "json") as read:
            report = self.fixture.reconcile()
        self.assert_blocked(report)
        read.assert_not_called()
        self.assertEqual(report["diagnostics"][0]["stage"], "seal")

    def test_integer_uids_full_reconciliation_and_strict_provenance(self):
        with TemporaryDirectory() as temp:
            fx = SyntheticGate(Path(temp), integer_uids=True)
            report = fx.reconcile()
            self.assertEqual(report["diagnostics"], [])
            self.assertEqual(report["status"], "AUDIT_PASSED")
            ledger = fx.ledger(0, gate.ADJ)
            sidecar = fx.c2 / f"released/{gate.ADJ}/eps_2/b0_k00.json"
            with (
                altered(ledger, lambda obj: obj["rows"][0].update(source_uid=False)),
                altered(sidecar, lambda obj: obj["provenance"].update(source_uid=False)),
            ):
                report = fx.reconcile()
            self.assert_blocked(report)
            self.assertEqual({(d["path"], d["category"], d["field"]) for d in report["diagnostics"]}, {
                (str(ledger), "provenance", "rows[0].source_uid"),
                (str(sidecar), "provenance", "source_uid"),
            })

    def test_invalid_uids_and_type_mismatched_rows_are_rejected(self):
        protocol, splits = sources_and_splits(integer_uids=True)
        manifest = {"splits": splits}
        for value in (False, True, -1, "", None, 0.0):
            with self.subTest(uid=value):
                protocol["sources"][0]["uid"] = value
                with self.assertRaises(gate.ArtifactError) as err:
                    gate.expected_sources(manifest, protocol)
                self.assertEqual(err.exception.field, "uid")
        for pos, value in ((0, False), (1, True), (0, "0"), (0, 0.0)):
            with self.subTest(pos=pos, source_uid=value):
                row = {"block_id": 0, "pos": pos, "source_uid": value, "dataset": "COCO"}
                with self.assertRaises(gate.ArtifactError) as err:
                    gate.validate_id(row, 0, pos, {pos: (pos, "COCO")})
                self.assertEqual(err.exception.field, f"rows[{pos}].source_uid")
        rows = [{"block_id": 0, "pos": pos, "source_uid": uid, "dataset": "COCO"}
                for pos, uid in enumerate((0, "0"))]
        self.assertEqual(gate.join_paired_rows(rows, rows[::-1], expected_n=2), (rows, rows))

    def test_full_scope_requires_c2_and_c3_c1_c3_is_explicit(self):
        missing = self.fixture.c2 / f"pgd_pc_{gate.ADJ}_released.json"
        with altered(missing):
            full = self.fixture.reconcile()
            partial_report = self.fixture.reconcile(scope="c1-c3")
        self.assert_blocked(full)
        self.assertTrue(any(x["path"] == str(missing) for x in full["diagnostics"]))
        self.assertEqual(partial_report["status"], "AUDIT_PASSED")
        self.assertEqual(partial_report["required_stages"], ["C1", "C3"])
        self.assertNotIn("stage_c2", partial_report)
        with altered(self.fixture.c3):
            self.assert_blocked(self.fixture.reconcile(scope="c1-c3"))

    def test_multiple_corrupt_artifacts_block_decision(self):
        fx = self.fixture

        def swap_uids(obj):
            a, b = obj["rows"][:2]
            a["source_uid"], b["source_uid"] = b["source_uid"], a["source_uid"]

        where = [
            (fx.ledger(4, gate.FULL, "sibling_imprint_s150"), None, None, "missing_file", ""),
            (fx.ledger(1, gate.ADJ, "clean", gate.VAE), None, b'{"rows": [', "schema", ""),
            (fx.ledger(0, gate.DCT), lambda x: x.update(arm=gate.ADJ), None, "provenance", "arm"),
            (fx.ledger(0, gate.APP_D), swap_uids, None, "provenance", "source_uid"),
            (fx.arm_path(3, gate.FAR) / "prep_meta.json", lambda x: x["rows"][0].update(dataset="SDP"),
             None, "provenance", "dataset"),
            (fx.ledger(1, gate.DCT), lambda x: x["provenance"].update(
                cal_sha256="a" * 64, manifest_sha256="b" * 64, key_sha256="c" * 64, rel_images_sha256="d" * 64,
                arm_config_sha256="e" * 64), None, "provenance", "key_sha256"),
            (fx.ledger(2, gate.ADJ), lambda x: x["rows"][0]["verdicts_primary"].update(t94="Maybe"),
             None, "accounting", "verdicts_primary"),
            (fx.ledger(2, gate.APP_D), lambda x: x["rows"][0]["verdicts_primary"].pop("t995_aux"),
             None, "accounting", "verdicts_primary"),
            (fx.ledger(3, gate.ADJ), lambda x: x["rows"][0].pop("verdicts_primary"), None, "schema", ""),
            (fx.arm_path(0, gate.FAR) / "imprint_live/cross_imprint/00_s150.png", None, b"different bytes",
             "provenance", "sha256"),
            (fx.arm_path(4, gate.APP_D) / "imprint_live/sibling_imprint/imprint_fidelity.json",
             lambda x: x.update(rows=x["rows"][:-1]), None, "accounting", "rows.pos"),
            (fx.c2 / f"pgd_pc_{gate.DCT}_released.json",
             lambda x: x["eps"]["2"]["matched_coco20"].update(n=21), None, "accounting", "matched_coco20"),
            (fx.c3, lambda x: x["gateC_raw_match_point"]["spatial"].update(union_5keys_hits=1),
             None, "accounting", "union_5keys_hits"),
        ]
        with ExitStack() as stack:
            for path, change, contents, _, _ in where:
                stack.enter_context(altered(path, change, contents=contents))
            report = fx.reconcile()
        self.assert_blocked(report)
        for path, _, _, category, field in where:
            self.assertTrue(any(d["path"] == str(path) and d["category"] == category and field in d["field"]
                                for d in report["diagnostics"]), path)
        for field in ("cal_sha256", "manifest_sha256", "arm_config_sha256", "rel_images_sha256"):
            self.assertTrue(any(d["field"] == f"provenance.{field}" for d in report["diagnostics"]), field)

    def test_provenance_only_failure_suppresses_passing_decision(self):
        p = self.fixture.ledger(0, gate.ADJ, "sibling_imprint_s150", gate.VAE)
        with altered(p, lambda x: x["provenance"].update(images_sha256="0" * 64)):
            report = self.fixture.reconcile(scope="c1-c3")
        self.assert_blocked(report)
        self.assertEqual([x["field"] for x in report["diagnostics"]], ["provenance.images_sha256"])

    def test_pairing_failure_writes_blocking_diagnostic_and_replaces_old_report(self):
        fx = self.fixture
        out = fx.root / "report.json"
        write_json(out, {"status": "AUDIT_PASSED", "primary_endpoint_decision": {"sibling_superiority_pass": True}})
        with mock.patch.object(gate, "join_paired_rows", side_effect=AssertionError("synthetic pairing failure")):
            result = gate.main(["--c1-dir", str(fx.c1), "--manifest", str(fx.manifest), "--protocol", str(fx.protocol),
                                "--out", str(out), "--scope", "c1-c3", "--frozen-dir", str(fx.frozen_dir)])
        self.assertEqual(result, 1)
        report = read_json(out)
        self.assert_blocked(report)
        self.assertEqual(len([d for d in report["diagnostics"] if d["category"] == "pairing"]), len(gate.PAIRED_SPECS))

    def test_frozen_dir_cli_default_and_override(self):
        fx = self.fixture
        args = ["--c1-dir", str(fx.c1), "--manifest", str(fx.manifest), "--protocol", str(fx.protocol),
                "--out", str(fx.root / "report.json")]
        with mock.patch.object(gate, "reconcile", return_value={"status": "AUDIT_PASSED", "diagnostics": []}) as run:
            self.assertEqual(gate.main(args), 0)
            self.assertEqual(run.call_args.kwargs["frozen_dir"], gate.FROZEN_DIR)
            self.assertEqual(gate.main([*args, "--frozen-dir", str(fx.frozen_dir)]), 0)
            self.assertEqual(run.call_args.kwargs["frozen_dir"], fx.frozen_dir)

    def test_frozen_protocol_pin_and_producer_arm_config(self):
        self.assert_blocked(self.fixture.reconcile(protocol_sha256="0" * 64))
        module = ast.parse((HERE / "stageC1_confirm100_runner.py").read_bytes())
        specs = next(n.value for n in module.body if isinstance(n, ast.AnnAssign) and n.target.id == "CORE_ARMS")
        config = eval(compile(ast.Expression(specs), "<frozen arm specs>", "eval"), {"__builtins__": {"dict": dict}})
        self.assertEqual(gate.ARM_CONFIG, {k: c2.config_sha256(v) for k, v in config.items()})
