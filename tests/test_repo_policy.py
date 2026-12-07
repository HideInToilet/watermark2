"""Unit tests for executable repository policy, schema, and static lints."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.repo_policy.lint import (
    lint_active_docs,
    lint_blind_verifier_constants_sync,
    lint_compute_and_gpu_policy,
    lint_gs_strict_working_point,
    lint_no_numeric_cuda_visible_devices,
    lint_no_weights_or_keys_in_git,
    lint_private_verifier_isolation,
    run_all_lints,
)
from tools.repo_policy.policy import (
    BLIND_VERIFIER_POLICY,
    COMPUTE_POLICY,
    GS_WORKING_POINT,
    validate_env_offline_contract,
    validate_null_union_consistency,
    validate_project_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRepoPolicyLiveRepo(unittest.TestCase):
    def test_all_lints_including_strict_docs_pass_on_repo(self) -> None:
        findings = run_all_lints(REPO_ROOT, strict_docs=True)
        self.assertEqual(findings, [], msg=f"Unexpected findings: {findings}")

    def test_gs_strict_working_point_boundary(self) -> None:
        self.assertFalse(GS_WORKING_POINT.is_accepted(181))
        self.assertTrue(GS_WORKING_POINT.is_accepted(182))
        with self.assertRaises(ValueError):
            GS_WORKING_POINT.is_accepted(257)
        with self.assertRaises(ValueError):
            GS_WORKING_POINT.is_accepted(True)  # type: ignore[arg-type]

    def test_server196_authorizes_four_pinned_gpus(self) -> None:
        host = COMPUTE_POLICY.hosts["196"]
        self.assertEqual(dict(host.authorized_gpu_uuids), {
            0: "GPU-71ab6141-d73f-bb46-c691-043588feffa4",
            1: "GPU-de8df596-f835-cf49-ff24-97ac7e6e2a09",
            2: "GPU-a2e11b2f-60b2-0ac3-4053-97aafc75e2de",
            3: "GPU-3caee5f7-b7d6-3e8e-88ed-e4947765f745",
        })
        self.assertEqual(host.excluded_gpu_indices, ())
        self.assertEqual(host.max_concurrent_gpus, 4)

    def test_server249_excludes_gpu6(self) -> None:
        p249 = COMPUTE_POLICY.hosts["249"]
        self.assertIn(6, p249.excluded_gpu_indices)
        self.assertNotIn(6, p249.authorized_gpu_uuids)

    def test_env_offline_contract_handles_optional_hf_home_and_uuid_only_cuda(self) -> None:
        h196 = COMPUTE_POLICY.hosts["196"]
        uuids = dict(h196.authorized_gpu_uuids)
        # Omitted HF_HOME is valid (bind_authorized_gpu populates it per host)
        self.assertEqual(
            validate_env_offline_contract({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}, h196, uuids),
            [],
        )
        # Mismatched HF_HOME is rejected
        errs = validate_env_offline_contract(
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HOME": "/wrong/cache"},
            h196,
            uuids,
        )
        self.assertTrue(any("HF_HOME" in e for e in errs))
        # Numeric CUDA_VISIBLE_DEVICES is rejected; pinned UUIDs accepted
        errs_num = validate_env_offline_contract(
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "2,3"},
            h196,
            uuids,
        )
        self.assertTrue(any("GPU-" in e for e in errs_num))
        self.assertEqual(
            validate_env_offline_contract(
                {
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "CUDA_VISIBLE_DEVICES": ",".join(uuids.values()),
                },
                h196,
                uuids,
            ),
            [],
        )

    def test_null_union_consistency_bounds(self) -> None:
        validate_null_union_consistency([0, 1, 0, 1, 0], 2, 2000)
        validate_null_union_consistency([0, 1, 0, 1, 0], 1, 2000)
        with self.assertRaises(ValueError):
            validate_null_union_consistency([0, 2, 0], 1, 2000)  # union < max
        with self.assertRaises(ValueError):
            validate_null_union_consistency([1, 1, 0], 3, 2000)  # union > sum
        with self.assertRaises(ValueError):
            validate_null_union_consistency([], 1, 2000)  # empty keys with nonzero union


class TestRepoPolicySyntheticViolations(unittest.TestCase):
    def test_lint01_flags_weights_keys_and_large_blobs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model.safetensors").write_bytes(b"x")
            (root / "private_key_block0.json").write_text("{}", encoding="utf-8")
            (root / "huge.dat").write_bytes(b"0" * (5 * 1024 * 1024 + 1))
            findings = lint_no_weights_or_keys_in_git(
                root, ["model.safetensors", "private_key_block0.json", "huge.dat"]
            )
            self.assertEqual(len(findings), 3)
            self.assertTrue(all(f.rule_id == "LINT-01" for f in findings))

    def test_lint02_flags_stale_docstring_wrong_gpu_and_aliyun(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            core = root / "experiments/gateC_confirm_20261203/gateC_core.py"
            core.parent.mkdir(parents=True)
            core.write_text(
                '"""Server 196 GPU 0 ONLY"""\n'
                'SERVER196_AUTHORIZED_UUIDS = {0: "GPU-bad"}\n'
                'SERVER249_AUTHORIZED_UUIDS = {6: "GPU-banned"}\n',
                encoding="utf-8",
            )
            bad_script = root / "scripts/install.sh"
            bad_script.parent.mkdir(parents=True)
            bad_script.write_text("pip install -i https://mirrors.aliyun.com/pypi/simple/ foo\n", encoding="utf-8")
            findings = lint_compute_and_gpu_policy(root, ["scripts/install.sh"])
            details = " | ".join(f.detail for f in findings)
            self.assertIn("GPU 0 ONLY", details)
            self.assertIn("GPU index 6 is forbidden", details)
            self.assertIn("HF_HUB_OFFLINE", details)
            self.assertIn("mirrors.aliyun.com", details)

    def test_lint03_flags_nonstrict_181_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nb = root / "experiments/gateC_confirm_20261203/post_gateC_prep/native_baselines.py"
            nb.parent.mkdir(parents=True)
            nb.write_text("GS_BITS = 256\nGS_ACCEPT_MIN = 181\n", encoding="utf-8")
            c3 = root / "experiments/gateC_confirm_20261203/stageC3_null2000_audit.py"
            c3.write_text("if mm_sp >= 181:\n    pass\n", encoding="utf-8")
            findings = lint_gs_strict_working_point(root)
            self.assertGreaterEqual(len(findings), 2)
            self.assertTrue(all(f.rule_id == "LINT-03" for f in findings))

    def test_lint04_flags_draft_oracle_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c2 = root / "experiments/gateC_confirm_20261203/stageC2_pgd_pc.py"
            c2.parent.mkdir(parents=True)
            c2.write_text(
                'import argparse\np = argparse.ArgumentParser()\n'
                'p.add_argument("--target-mode", default="draft_oracle")\n',
                encoding="utf-8",
            )
            findings = lint_private_verifier_isolation(root)
            self.assertTrue(any(f.rule_id == "LINT-04" for f in findings))

    def test_lint07_rejects_duplicate_gpu_keys_prose_bloat_and_lylei5(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "reports").mkdir()
            (root / "reports/README.md").write_text("# ok\n", encoding="utf-8")
            bad = {
                "schema_version": 3,
                "project_name": "watermark2",
                "updated_at": "2026-12-07",
                "status": "x" * 350,
                "active_experiment": "gateC",
                "execution_authorized": True,
                "active_runs": [],
                "queued_runs": [],
                "evidence_index": "reports/README.md",
                "latest_progress_report": "reports/missing.md",
                "gate_c_artifacts": {},
                "compute_hosts": {},
                "allowed_gpu_indices": [0, 1],
                "pypi_index": "https://mirrors.aliyun.com/pypi/simple/",
                "automatic_aliyun_fallback": True,
                "local_compute_allowed": True,
                "legacy": "https://github.com/lylei5/watermark2",
            }
            errs = validate_project_state(bad, root)
            joined = " | ".join(errs)
            self.assertIn("schema_version", joined)
            self.assertIn("Forbidden duplicated top-level GPU keys", joined)
            self.assertIn("Prose bloat", joined)
            self.assertIn("Stale lylei5", joined)
            self.assertIn("does not exist", joined)

    def test_lint08_flags_broken_link_abs_path_and_stale_prose(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "AGENTS.md").write_text(
                "Experiment execution is paused.\n"
                "See [missing](docs/NOPE.md) and [abs](C:/Users/alice/x.py) "
                "and https://github.com/lylei5/watermark2\n",
                encoding="utf-8",
            )
            findings = lint_active_docs(root, ["AGENTS.md"])
            details = " | ".join(f.detail for f in findings)
            self.assertIn("Stale github.com/lylei5/", details)
            self.assertIn("Hardcoded machine-local absolute path", details)
            self.assertIn("stale_paused_claim", details)
            self.assertIn("Broken relative link", details)

    def test_lint09_flags_blind_verifier_threshold_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            core = root / "experiments/gateC_confirm_20261203/gateC_core.py"
            core.parent.mkdir(parents=True)
            core.write_text(
                "def verify_sample_blind(*, ref_z1_th: float = 3.0, ref_torig_th: float = 1.0):\n    return {}\n",
                encoding="utf-8",
            )
            findings = lint_blind_verifier_constants_sync(root)
            self.assertEqual(len(findings), 2)
            self.assertTrue(all(f.rule_id == "LINT-09" for f in findings))

    def test_lint10_flags_numeric_cuda_visible_devices(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runner = root / "experiments/gateC_confirm_20261203/bad_runner.py"
            runner.parent.mkdir(parents=True)
            runner.write_text('import os\nos.environ["CUDA_VISIBLE_DEVICES"] = "0,1"\n', encoding="utf-8")
            findings = lint_no_numeric_cuda_visible_devices(root, ["experiments/gateC_confirm_20261203/bad_runner.py"])
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0].rule_id, "LINT-10")


class TestStopVerificationHook(unittest.TestCase):
    @staticmethod
    def _load_hook():
        import importlib.util

        hook_path = REPO_ROOT / ".agents/hooks/verify_on_stop.py"
        spec = importlib.util.spec_from_file_location("watermark2_verify_on_stop", hook_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_hooks_json_schema_is_valid(self) -> None:
        hooks_cfg = json.loads((REPO_ROOT / ".agents/hooks.json").read_text(encoding="utf-8"))
        self.assertIn("watermark2-stop-verify", hooks_cfg)
        stop_list = hooks_cfg["watermark2-stop-verify"]["Stop"]
        self.assertEqual(stop_list[0]["type"], "command")
        self.assertTrue((REPO_ROOT / ".agents/hooks/verify_on_stop.py").exists())

    def test_hook_skips_non_normal_stop_and_loop_cap(self) -> None:
        mod = self._load_hook()
        self.assertEqual(mod.evaluate_stop_hook({"terminationReason": "USER_CANCELED"}), {"decision": "stop"})
        self.assertEqual(
            mod.evaluate_stop_hook({"terminationReason": "NO_TOOL_CALL", "continuationActive": True, "executionNum": 2}),
            {"decision": "stop"},
        )

    def test_hook_continues_on_dirty_lint_failure_and_stops_when_clean(self) -> None:
        from unittest.mock import patch

        mod = self._load_hook()
        with patch.object(mod, "_run_cmd", return_value=(0, "")):
            self.assertEqual(mod.evaluate_stop_hook({"terminationReason": "NO_TOOL_CALL"}), {"decision": "stop"})

        def fake_fail(cmd, cwd):
            if cmd[:2] == ["git", "status"]:
                return 0, " M AGENTS.md"
            if "tools.repo_policy.check" in cmd:
                return 1, "[LINT-08] AGENTS.md: broken link"
            return 0, "OK"

        with patch.object(mod, "_run_cmd", side_effect=fake_fail):
            out = mod.evaluate_stop_hook({"terminationReason": "NO_TOOL_CALL"})
            self.assertEqual(out["decision"], "continue")
            self.assertIn("LINT-08", out["reason"])


if __name__ == "__main__":
    unittest.main()
