import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calibration as cal
import confirm
import reconcile
from protocol import ARMS, BLOCKS_BY_GPU, TRACKS


class ProductionTest(unittest.TestCase):
    def calibration_fixture(self):
        cohorts = {"cal64": [{"uid": i} for i in range(64)], "aux_pc_100": [{"uid": 100 + i} for i in range(100)]}
        shards = []
        for slot in range(4):
            arm, c, p = cal.part(slot)
            shards.append({
                "slot": slot, "arm": arm, "manifest_sha256": cal.MANIFEST_SHA, "purifier_metadata": {},
                "aux_uid": [r["uid"] for r in cohorts["aux_pc_100"][p]], "aux_drifts": [[0., 0, 0, 0]] * 25,
                "cal_uid": [r["uid"] for r in cohorts["cal64"][c]],
                "clean_drifts": [{"ham_bits": 0, "cos_drift": 0.}] * 32,
                "scores": {t: list(range(c.start, c.stop)) for t in TRACKS},
            })
        return shards, cohorts

    def test_pc_eligibility_is_applied_before_operating_points(self):
        shards, cohorts = self.calibration_fixture()
        pc, result = cal.freeze(shards, cohorts)
        self.assertEqual(pc["n_disjoint_clean"], 100)
        self.assertEqual(result["diagnostics"], [])
        self.assertEqual(result["operating_points"][TRACKS[0]][ARMS[0]]["matched92"]["accepted"], 59)
        shards[0]["clean_drifts"][:4] = [{"ham_bits": 1, "cos_drift": 0.}] * 4
        _, result = cal.freeze(shards, cohorts)
        self.assertEqual(result["feasibility"][TRACKS[0]]["eligible"][ARMS[0]], 60)
        self.assertEqual(result["feasibility"][TRACKS[0]]["matched_attainable_at_least_59"], [59, 60])
        self.assertEqual(result["operating_points"], {})
        self.assertEqual(len(result["diagnostics"]), 2)

    def test_boolean_calibration_uid_refused(self):
        shards, cohorts = self.calibration_fixture()
        shards[0]["cal_uid"][0] = False
        with self.assertRaisesRegex(ValueError, "Invalid calibration shard"):
            cal.freeze(shards, cohorts)

    def test_only_the_two_recovery_markers_can_unseal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logs = root / "confirm128/logs"
            logs.mkdir(parents=True)
            for index in (0, 1, 2):
                (logs / f"GPU{index}_ALL_DONE").touch()
            with patch.object(Path, "read_bytes", side_effect=AssertionError("read before unseal")):
                self.assertEqual(reconcile.run(root, "bad"), {"status": "STILL_SEALED"})

    def test_missing_or_tampered_artifact_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Missing regular artifact"):
                reconcile.artifact_digests(root, 0, 0)
            with patch.object(reconcile, "artifact_digests", return_value={"image.png": "a" * 64}):
                with self.assertRaisesRegex(ValueError, "Artifact digest mismatch"):
                    reconcile.verify_production_block(root, 0, 0, {"artifacts": {"image.png": "b" * 64}}, {}, {})

    def test_confirmation_schedule(self):
        self.assertEqual(BLOCKS_BY_GPU, {2: (0, 2, 4, 6), 3: (1, 3, 5, 7)})
        self.assertEqual(sorted(b for bids in BLOCKS_BY_GPU.values() for b in bids), list(range(8)))
        self.assertEqual(len(confirm.CORE), 17)
        self.assertEqual(len(confirm.IMPRINT), 4)
        self.assertEqual(confirm.identities(ARMS[0], 0, [{"uid": 0, "dataset": "COCO"}], [{"uid": 10}])[0]["source_uid"], 0)
        for slot in BLOCKS_BY_GPU:
            batches = list(confirm.resume_batches(slot))
            self.assertEqual(sorted(b for _, _, bs in batches[:2] for b in bs), list(BLOCKS_BY_GPU[slot]))
            self.assertEqual(batches[-1], (ARMS[1], slot, BLOCKS_BY_GPU[slot]))
            for b in BLOCKS_BY_GPU[slot]:
                dct, appd = reconcile.paths_for_block(Path("confirm128"), slot, b)
                self.assertEqual(dct[1].parts[1], f"gpu{b % 4}")
                self.assertEqual(appd[1].parts[1], f"gpu{slot}")

    def test_production_adapter_schedules_every_imprint_block(self):
        from experiments.gateC_confirm_20261203.tests.test_imprint_writer_lock import load_runner

        fcntl = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=Mock())
        points = {t: {a: {p: {"threshold": 0.5} for p in ("cal64_94", "matched92")} for a in ARMS} for t in TRACKS}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(sys.modules, {"fcntl": fcntl}),
              patch.object(Path, "symlink_to")):
            root = Path(tmp)
            c1 = load_runner(root)
            aux = root / "aux.json"
            aux.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid Imprint lock scope"):
                with c1.lock_imprint_strata(root / "gatec", [ARMS[0]], (5,), ("cross_imprint",)):
                    self.fail("Gate C accepted block 5")
            for slot, bids in BLOCKS_BY_GPU.items():
                work = root / f"gpu{slot}"
                confirm.adapt(c1, work, {"confirm128": [], "confirm128_covers": []}, bids, aux, points, {}, [])
                for arm in ARMS:
                    with patch.object(c1, "_run_confirm_imprint") as task:
                        c1.cmd_run_confirm_imprint([arm], blocks=list(bids), verify_vae151=True)
                        task.assert_called_once_with([arm], 4, list(bids), c1.IMPRINT_STRATA, False, verify_vae151=True)
                locks = set(p.name for p in (work / ".imprint_locks").glob("*.lock"))
                self.assertEqual(locks, {f"{a}.block_{b}.{s}.lock" for a in ARMS for b in bids for s in c1.IMPRINT_STRATA})
            for invalid in (-1, 8):
                with self.assertRaisesRegex(ValueError, "Invalid Imprint lock scope"):
                    c1.cmd_run_confirm_imprint([ARMS[0]], blocks=[invalid])

    def test_d2_higher_blocks_publish_the_frozen_budget_and_identity(self):
        bits = np.zeros((1, 128), dtype=np.uint8)
        ms = Mock()
        ms.encode_sscd.return_value = bits
        ms.encode_dinov2_128.return_value = bits
        ms.invert_plain_ddim.return_value = bits
        core = Mock()
        core.binarize_sscd.return_value = bits
        core.verify_sample_blind.return_value = {"invalid_input": False, "sign_detected": True,
                                                "ecc_decoded": True, "index_hat": 0}
        c2 = Mock()
        c2.publish_adversarial.return_value = (object(), 2, "a" * 64)
        c2.verifier_t94.return_value = "Watermarked"
        c1 = Mock()
        c1.CORE_ARMS = {arm: {"hash_mode": "test", "veto_before_ecc": False} for arm in ARMS}
        pc = {"sscd_q128_ham_q99": 1, "sscd_cos_drift_q99": 1.0, "dinov2_128_ham_q99": 1}
        with (tempfile.TemporaryDirectory() as tmp, patch.object(confirm, "BLOCK_SIZE", 1),
              patch.object(confirm, "features", return_value=(bits, [{"ham_bits": 0, "cos_drift": 0.0}]))):
            for arm in ARMS:
                for bid in (5, 6, 7):
                    block = Path(tmp) / arm / str(bid)
                    imprint = block / "imprint_live/cross_imprint"
                    imprint.mkdir(parents=True)
                    (imprint / "imprint_fidelity.json").write_text(json.dumps({"rows": [{"sha256_s150": "b" * 64}]}))
                    (block / "prep_meta.json").write_text(json.dumps({"rows": [{"png_sha256": "c" * 64}]}))
                    ids = confirm.identities(arm, bid, [{"uid": 16 * bid, "dataset": "COCO"}], [{"uid": 1000 + bid}])
                    c2.publish_adversarial.reset_mock()
                    rows = list(confirm.d2(c1, c2, core, ms, arm, bid, block, ids, [object()], pc, None, None, .5, {}))
                    self.assertEqual(len(rows), 7)
                    self.assertEqual([c.args[3] for c in c2.publish_adversarial.call_args_list], [2, 4, 8, 12])
                    self.assertTrue(all(c.args[4]["block_id"] == bid for c in c2.publish_adversarial.call_args_list))
                    c1.load_existing_key.assert_called_with(f"confirm_block_{bid}")


if __name__ == "__main__":
    unittest.main()
