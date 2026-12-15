import json
import unittest

from tools.repo_policy.guard import inspect_runner, PROJECT
from tools.repo_policy.policy import COMPUTE_POLICY, validate_env_offline_contract, validate_project_state
from tools.repo_policy.verify import checks, ROOT


class PolicyBoundaryTests(unittest.TestCase):
    def findings(self, source):
        return list(inspect_runner("experiments/runner.py", source.encode()))

    def test_unmanaged_signals(self):
        self.assertTrue(self.findings("from os import kill as stop\nstop(123, 9)"))
        spawn = "def watch():\n    p = subprocess.Popen(argv, start_new_session=True)\n"
        signal = "    os.killpg(p.pid, s)"
        self.assertFalse(self.findings(spawn + signal))
        for bad in (spawn.replace("True", "False"), spawn + "    p = other\n",
                    spawn + "def unrelated(p):\n"):
            self.assertTrue(self.findings(bad + signal))

    def test_loader_and_path_boundaries(self):
        for source in ("from huggingface_hub import snapshot_download as fetch\nfetch('model')",
                       "m.from_pretrained(path, local_files_only=flag)",
                       f"Path('{PROJECT}/../other').unlink()",
                       f"open('{PROJECT}_old/test', 'w')"):
            self.assertTrue(self.findings(source))
        self.assertFalse(self.findings("m.from_pretrained(path, local_files_only=True)"))
        self.assertFalse(self.findings(f"Path('{PROJECT}/file').touch()"))

    def test_host_membership(self):
        host = COMPUTE_POLICY.hosts["249"]
        uuid = next(iter(host.authorized_gpu_uuids.values()))
        env = dict(COMPUTE_POLICY.offline_env, CUDA_VISIBLE_DEVICES=uuid)
        self.assertFalse(validate_env_offline_contract(env, host))
        for bad in (uuid + ",", uuid + "," + uuid, "GPU-unknown"):
            self.assertTrue(validate_env_offline_contract(dict(env, CUDA_VISIBLE_DEVICES=bad), host))
        self.assertTrue(validate_env_offline_contract(env, host, {}))

    def test_state_must_match_authorization_and_workspace(self):
        for key, patch in (("execution_authorized", 1), ("queued_runs", ["test"]),
                           ("active_runs", ["test"]), ("gate_f_artifacts", {"design": "../outside"}),
                           ("gate_f_artifacts", {"design": None}),
                           ("gate_e_artifacts", {"imprint_measured": 0}),
                           ("gate_g_artifacts", {"full_run_scheduled": True}),
                           ("gate_g_artifacts", {"issuer_fresh_indices": [False]}),
                           ("gate_g_artifacts", {"protocol": str(ROOT / "README.md")})):
            state = json.loads((ROOT / "project_state.json").read_bytes())
            state.update(execution_authorized=False)
            state[key] = patch
            self.assertTrue(validate_project_state(state, ROOT), key)
        state = json.loads((ROOT / "project_state.json").read_bytes())
        state["compute_hosts"]["249"]["workspace_root"] += "_old"
        self.assertTrue(validate_project_state(state, ROOT))

    def test_hook_and_ci_share_required_suites(self):
        required = dict(checks())
        self.assertEqual(list(required), ["repo_policy.check --strict-docs", "tests",
                                          "experiments/gateC_confirm_20261203/tests"])
        self.assertIn("--strict-docs", next(iter(required.values())))
        ci = dict(checks(full=True))
        self.assertTrue(required.items() <= ci.items())
        self.assertIn("experiments/gateG_transfer_20261212/tests", ci)
        self.assertIn("scripts/defense", ci)
