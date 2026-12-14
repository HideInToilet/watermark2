"""Finish the frozen SDXL Core matrix from the owner-only interrupted v2.1 run."""

from argparse import Namespace
import os
from pathlib import Path
import shutil

from experiments.gateE_sdxl_dct128 import run as e
from experiments.gateE_sdxl_dct128.protocol import require

BASE = Path("/data/liyanlei/watermark2_exp/gateE_sdxl_dct128")
SOURCE = BASE / "runs/v2_1"
OUTPUT = BASE / "runs/v2_1_recovery_20261212"
RUN = "ac240a3efa12205344d6d7b01457f48c2b283a3f457eaf0838b974ba1e56c450"
CAL = "bd6951c52753ae33accfa1c82783991c2eda8e63eb74855b7e65b40f2ac7482d"
QUEUE = "c8b7f52f29a1a9c3ab8cc539803b11bcfbe248e6af3e9c3fa93089ac85ff3d92"
LOCK = "68a77c98a429d954c5318276d86e1adae3cd7d338824632ae20f8f4069c5b442"


def inventory(root):
    jobs = root / "confirmation/confirm-core/jobs"
    return {p.relative_to(jobs).as_posix(): e.file_sha256(p) for p in sorted(jobs.rglob("*.json"))}


def main():
    os.umask(0o077)
    host = e.COMPUTE_POLICY.hosts["196"]
    args = Namespace(output=e.assets.output_path(OUTPUT, host), queue=BASE / "inputs/queue.json",
                     queue_sha=QUEUE, run_sha=RUN, calibration_sha=CAL, asset_lock=BASE / "inputs/asset_lock.json",
                     asset_lock_sha=LOCK, images=Path("/data/liyanlei/genstego_sota_assets/datasets/coco2017/raw/val2017"),
                     phase=e.CONFIRM_CORE, dtype="bf16", null_summary=None, null_summary_sha=None,
                     imprint_per_block=None, imprint_inner_ckpt=None)
    require(e.assets.output_path(SOURCE, host) == SOURCE and SOURCE.is_dir(), "Original run missing")
    with e.writer_lock(SOURCE):
        run = e.cohorts.pinned_read(SOURCE / "run.json", RUN, "frozen run")
        smoke_path = BASE / "runs/v2_1_smoke_gpu0/smoke_summary.json"
        smoke = e.cohorts.pinned_read(smoke_path, run["smoke_summary_sha256"], "smoke")
        sm = e.cohorts.pinned_read(smoke_path.with_name("run.json"), smoke["run_sha256"], "smoke manifest")
        require(smoke["status"] == "SMOKE_COMPLETE" and sm["mode"] == "smoke"
                and sm["code"] == e.code_fingerprint() == run["code"]
                and sm["queue_sha256"] == QUEUE == run["queue_sha256"]
                and sm["asset_lock_sha256"] == LOCK == run["asset_lock_sha256"]
                and sm["dtype"] == args.dtype == run["dtype"] and run["mode"] == "production"
                and sm["gpu"]["uuid"] == run["gpus"][0]["uuid"]
                and e.PROTOCOL_SHA == run["protocol_sha256"], "Frozen provenance differs")
        require(not any(p.is_symlink() for p in SOURCE.rglob("*")), "Linked source entry")
        queue = e.load_queue(args, check_images=True)
        cal = e.load_calibration(SOURCE, CAL, RUN)
        panel = e.Panel(queue, None, e.Checkpoints(SOURCE, RUN), run["key_sha256"])
        e.rebuild_calibration(panel, cal, RUN)
        null = e.null_evidence(panel, args, run, cal, complete=True)
        require(null["accounting"]["failed"] == 0 and e.config_sha256(null) ==
                e.config_sha256(e.read(SOURCE / "null200_summary.json")), "Null did not replay")
        before = inventory(SOURCE)
        require(len(before) == 983 and sum(k.endswith("/summary.json") for k in before) == 30,
                "Interrupted checkpoint set differs")
        print("Replayed calibration and Null-200. Checking offline assets.", flush=True)
        static = e.static_preflight(args)
        require(static[3] == run["versions"] and static[4] == run["upstream_sha256"], "Runtime differs")
        current = e.check_pipeline_slots(host)
        require([{k: v for k, v in row.items() if k != "preflight_used_mib"} for row in current] == run["gpus"],
                "Worker GPU identity changed")
        shutil.copytree(SOURCE, OUTPUT, ignore=shutil.ignore_patterns(".writer.lock", "core-gpu*.log"))
    with e.writer_lock(OUTPUT):
        entropy, digests = e.entropy_file(OUTPUT, False)
        require(digests == run["key_sha256"] and inventory(OUTPUT) == before, "Snapshot mismatch")
        e.run_pipeline_stage(args, queue, static, run, RUN, entropy, "core",
                             [{f"block_{b}": 8 for b in (0, 1)}, {f"block_{b}": 8 for b in (2, 3)}], (cal, CAL))
        report = e.audit(args)
        after = inventory(OUTPUT)
        require(all(after[k] == v for k, v in before.items()) and len(after) == 992, "Checkpoint mutation")
        require(report["status"] == "AUDIT_PASSED" and all(
            row["failed"] == 0 for cond in report["confirm_core"]["conditions"].values()
            for row in cond["rates"].values()), "Core audit failure")
        digest = e.publish_json(OUTPUT / "gateE_core_summary.json", report)
        receipt = {"status": "GATE_E_CORE_DONE", "summary_sha256": digest, "run_sha256": RUN,
                   "calibration_sha256": CAL, "queue_sha256": QUEUE, "asset_lock_sha256": LOCK,
                   "wrapper_sha256": e.file_sha256(Path(__file__)), "before_sha256": e.config_sha256(before),
                   "after_sha256": e.config_sha256(after), "preserved": len(before),
                   "added": sorted(set(after) - set(before))}
        e.publish_json(OUTPUT / "GATE_E_CORE_DONE", receipt)
        print(receipt, flush=True)


if __name__ == "__main__":
    main()
