from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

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

    def test_all_markers_gate_any_result_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logs = root / "confirm128/logs"
            logs.mkdir(parents=True)
            for index in range(3):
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
        self.assertEqual(sorted(b for bids in BLOCKS_BY_GPU.values() for b in bids), list(range(8)))
        self.assertEqual(len(confirm.CORE), 17)
        self.assertEqual(len(confirm.IMPRINT), 4)
        self.assertEqual(confirm.identities(ARMS[0], 0, [{"uid": 0, "dataset": "COCO"}], [{"uid": 10}])[0]["source_uid"], 0)


if __name__ == "__main__":
    unittest.main()
