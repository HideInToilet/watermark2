from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.gateD_dct128_20261208.manifest import CaptionIndex, SPLITS, normalize, verify_disjoint
from experiments.gateD_dct128_20261208 import protocol as p


HERE = Path(__file__).resolve().parents[1]


class GateDTest(unittest.TestCase):
    def test_frozen_manifest_and_preregistration_contract(self):
        raw = (HERE / "frozen_manifest.json").read_bytes()
        manifest = json.loads(raw)
        prereg = p.read(HERE / "preregistration.json")
        self.assertEqual(sha256(raw).hexdigest(), prereg["manifest_sha256"])
        cohorts = manifest["cohorts"]
        self.assertEqual({k: len(v) for k, v in cohorts.items()}, SPLITS)
        verify_disjoint(cohorts)
        self.assertEqual([uid for b in manifest["confirm_blocks"] for uid in b["uids"]],
                         [r["uid"] for r in cohorts["confirm128"]])
        pins = p.read(HERE / "confirm_key_digests.json")
        self.assertEqual(set(pins), set(map(str, range(8))))
        self.assertEqual(len(set(pins.values())), 8)
        self.assertTrue(all(p.is_sha(h) for h in pins.values()))

    def test_near_duplicate_caption_and_photo(self):
        index = CaptionIndex([normalize("One  black DOG runs across a green field slowly.")])
        self.assertTrue(index.conflicts(normalize("one black dog runs across a green field slowly")))
        self.assertFalse(index.conflicts(normalize("three cats sleep beside a red lamp")))
        a = {"uid": 0, "sha256": "a" * 64, "prompt": "A green garden", "dhash64": "0000000000000000"}
        b = {"uid": 1, "sha256": "b" * 64, "prompt": "An empty house", "dhash64": "000000000000000f"}
        with self.assertRaisesRegex(ValueError, "Overlap"):
            verify_disjoint({"a": [a], "b": [b]})
        with self.assertRaisesRegex(ValueError, "invalid"):
            verify_disjoint({"a": [{**a, "uid": False}]})

    def test_cal64_matches_absolute_counts_and_retains_ties(self):
        a, b = p.ARMS
        scores = {a: list(range(64)), b: list(range(64))}
        scores[a][5] = scores[a][4]
        out = p.absolute_clean_points(scores)
        self.assertEqual([out[x]["matched92"]["accepted"] for x in (a, b)], [60, 60])
        self.assertEqual(out[a]["cal64_94"]["accepted"], 61)
        cal = {"manifest_sha256": "a" * 64, "operating_points": {track: out for track in p.TRACKS}}
        p.validate_calibration(cal, "a" * 64)
        out[a]["matched92"]["accepted"] = 59
        with self.assertRaisesRegex(ValueError, "matched-clean counts differ"):
            p.validate_calibration(cal, "a" * 64)
        with self.assertRaisesRegex(ValueError, "infeasible"):
            p.absolute_clean_points({a: [None] * 4 + list(range(60)), b: scores[b]})

    def test_seal_precedes_reads(self):
        with tempfile.TemporaryDirectory() as td, patch.object(Path, "read_bytes") as reader:
            self.assertEqual(p.reconcile(td, {}, "", "", {}), {"status": "STILL_SEALED"})
            self.assertEqual(p.reconcile_pinned_files(td, None, "", None, "", None, ""), {"status": "STILL_SEALED"})
            reader.assert_not_called()

    def test_eight_key_reconciliation_and_boolean_id_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            logs = root / "logs"
            logs.mkdir()
            keys = {str(i): f"{i:064x}" for i in range(8)}
            frozen = {"cohorts": {
                "confirm128": [{"uid": i, "dataset": "COCO"} for i in range(128)],
                "confirm128_covers": [{"uid": i} for i in range(128, 256)],
            }, "confirm_blocks": [{"block_id": i, "uids": list(range(16 * i, 16 * (i + 1)))} for i in range(8)]}

            def pin(name, data):
                path = root / name
                raw = json.dumps(data).encode()
                path.write_bytes(raw)
                return path, sha256(raw).hexdigest()

            manifest, manifest_hash = pin("manifest.json", frozen)
            calibration, cal_hash = pin("calibration.json", {
                "manifest_sha256": manifest_hash,
                "operating_points": {track: p.absolute_clean_points({arm: list(range(64)) for arm in p.ARMS})
                                     for track in p.TRACKS},
            })
            key_file, key_hash = pin("keys.json", keys)
            prov = {"manifest_sha256": manifest_hash, "calibration_sha256": cal_hash}

            def block(bid, bad_uid=False):
                doc = {"rows": [], "pc_rows": [], "provenance": {**prov, "key_sha256": keys[str(bid)]}}
                for pos in range(p.BLOCK_SIZE):
                    uid = bid * p.BLOCK_SIZE + pos
                    row = {"pos": pos, "block_id": bid, "source_uid": False if bad_uid and uid == 0 else uid,
                           "cover_uid": uid + 128, "dataset": "COCO", "pc_flag": False}
                    for arm, track, point, condition in product(p.ARMS, p.TRACKS, p.POINTS, p.ENDPOINTS):
                        accept = condition == "clean" or (condition.startswith("sibling") and arm == p.ARMS[1])
                        doc["rows"].append({**row, "arm": arm, "track": track, "point": point, "condition": condition,
                                            "pre_pc_accept": accept, "post_pc_accept": accept})
                    for arm, condition in product(p.ARMS, ("pgd_2", "pgd_4", "pgd_8", "pgd_12", *p.PC_CONDITIONS)):
                        doc["pc_rows"].append({**row, "arm": arm, "condition": condition,
                                               "pre_pc_accept": False, "post_pc_accept": False})
                raw = json.dumps(doc).encode()
                (root / f"block_{bid}.json").write_bytes(raw)
                return sha256(raw).hexdigest()

            def mark(gpu, bad_uid=False):
                ledger = {str(b): block(b, bad_uid) for b in p.BLOCKS_BY_GPU[gpu]}
                (logs / f"GPU{gpu}_ALL_DONE").write_text(json.dumps({"gpu_slot": gpu, "provenance": prov, "blocks": ledger}))

            for gpu in p.BLOCKS_BY_GPU:
                mark(gpu)
            report = p.reconcile_pinned_files(root, manifest, manifest_hash, calibration, cal_hash, key_file, key_hash)
            self.assertEqual(report["status"], "AUDIT_PASSED")
            self.assertTrue(report["primary_pass"])
            sibling = report["contrasts"]["plain_ddim50/matched92/sibling_imprint_s150"]
            self.assertEqual(sibling["block_sign_test"]["two_sided_p"], 0.0078125)
            report = p.reconcile_pinned_files(root, manifest, manifest_hash, calibration, "a" * 64, key_file, key_hash)
            self.assertEqual(report, {"status": "BLOCKED_BY_AUDIT", "diagnostic": "Frozen calibration SHA-256 mismatch"})
            mark(2, bad_uid=True)
            report = p.reconcile(root, frozen, manifest_hash, cal_hash, keys)
            self.assertEqual(report["status"], "BLOCKED_BY_AUDIT")
            self.assertIn("Expected 0, found False", report["diagnostic"])
