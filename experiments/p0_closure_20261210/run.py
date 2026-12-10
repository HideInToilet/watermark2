"""Verify and run P0 work on server 249 with one UUID bound per process."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

import numpy as np

from . import assets, carrier, track_a, track_b
from .ledger import MAX_BLOB_BYTES, MAX_CACHE_BYTES, MAX_ROW_BYTES, Ledger, entropy, exclusive, read, replace
from .panel import Panel
from .protocol import PROTOCOL, PROTOCOL_SHA, cohorts, digest, require, smoke_cases
from .runtime import build_runtime

MODULE = "experiments.p0_closure_20261210.run"


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def code_receipt(commit):
    require(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "Expected exact git commit")
    root = assets.ROOT
    lock = read(root / "source_manifest.json")
    require(lock["commit"] == commit and lock["files"], "Unexpected code release")
    files = lock["files"]
    actual_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                          if p.is_file() and p.name != "source_manifest.json")
    require(sorted(files) == actual_files, "Runtime code bundle has missing or unexpected files")
    for name, file_hash in files.items():
        path = root / name
        require(path.resolve().is_relative_to(root) and not path.is_symlink(), f"Invalid code bundle entry {name}")
        assets.pinned(path, file_hash)
    return {"commit": commit, "file_count": len(files), "manifest_sha256": digest(lock)}


def file_scope(track, smoke):
    return assets.RUN_ROOT / "smoke" / track if smoke else assets.RUN_ROOT / "full" / track


def planned_jobs(queue, track, smoke):
    return track_a.jobs(queue, smoke) if track == "A" else track_b.jobs(queue, smoke)


def max_full_bytes():
    config = cohorts(assets.read(assets.MANIFEST), assets.read(assets.SOURCE))
    max_rows = sum(len(planned_jobs(config, track, False)) for track in ("A", "B"))
    latent_count = len(config["a1"]) * len(track_a.A3_CONDITIONS)
    # Seed rows, summaries, source bundle, logs and filesystem allocation overhead.
    headroom = 128 * 2**20
    return max_rows * MAX_ROW_BYTES + latent_count * MAX_BLOB_BYTES + MAX_CACHE_BYTES + headroom


def owned_scope(path):
    require(path.resolve() == path and path.is_relative_to(assets.RUN_ROOT), f"Invalid output path {path}")
    for ancestor in (assets.RUN_ROOT, *[p for p in path.parents if p.is_relative_to(assets.RUN_ROOT)], path):
        require(not ancestor.exists() or (ancestor.is_dir() and ancestor.stat().st_uid == os.getuid()),
                f"Foreign output path {ancestor}")


def preflight(track, smoke, archive):
    report = assets.check_assets(track=track, smoke=smoke, archive=archive)
    report["time"] = timestamp()
    report["gpu_idle_receipt"] = assets.gpu_receipt(idle=True)
    if not report["errors"]:
        report["projected_full_max_bytes"] = max_full_bytes()
        require(report["projected_full_max_bytes"] + assets.disk_receipt()["run_allocated_bytes"] < assets.BUDGET_BYTES,
                "Projected total run footprint is 4 GiB or more")
    return report


def run_worker(args):
    assets.require_host()
    track = args.track
    uuid = assets.GPU["A" if args.smoke else track]
    expected_env = assets.environment(uuid)
    for key in (*assets.CACHE_VARS, "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "PYTHONDONTWRITEBYTECODE"):
        require(os.environ.get(key) == expected_env[key], f"Missing offline runtime setting {key}")
    require(Path(sys.executable) == assets.PYTHON, f"Unexpected Python executable {sys.executable}")
    owned_scope(assets.RUN_ROOT)
    root = file_scope(track, args.smoke)
    owned_scope(root)
    with exclusive(root):
        ledger = None
        try:
            if (root / f"TRACK_{track}_DONE").exists():
                require(read(root / "run.json")["run"]["config"]["code"] == code_receipt(args.commit),
                        "Completed track has a different code bundle")
                return
            (root / f"TRACK_{track}_FAILED").unlink(missing_ok=True)
            activity = root / "startup.json"
            replace(activity, {"pid": os.getpid(), "status": "starting", "uuid": uuid, "time": timestamp()})
            report_path = assets.RUN_ROOT / ("smoke_launch.json" if args.smoke else "full_launch.json")
            launch = read(report_path)
            require(not launch["errors"] and launch["code"] == code_receipt(args.commit)
                    and launch["archive"] == str(args.archive), "No compatible successful launcher gate")
            assets.disk_receipt()
            source = assets.read(assets.SOURCE)
            queue = cohorts(assets.read(assets.MANIFEST), source)
            if args.smoke:
                queue = {k: smoke_cases(v) for k, v in queue.items()}
            with np.load(assets.PROJECTIONS, allow_pickle=False) as bundle:
                q = np.ascontiguousarray(bundle["Q128"], dtype="<f8")
            require(carrier.array_sha(q) == assets.Q128_SHA, "Public projection changed after preflight")
            cal = assets.read(assets.C1_FROZEN / "cal50_frozen_thresholds.json")
            weights = np.asarray(assets.read(assets.C1_FROZEN / "tripwire_appD_aux_fit.json")["p_j"])
            require(weights.shape == (128,) and np.isfinite(weights).all()
                    and ((weights > 0.) & (weights < .5)).all(), "Invalid frozen AppD weights")
            pc = assets.read(assets.D_FROZEN / "pc_disjoint_cal100.json")
            secret = entropy(root)
            config = {"track": track, "smoke": args.smoke, "code": launch["code"], "uuid": uuid,
                      "cohorts": {k: [c.uid for c in v] for k, v in queue.items()},
                      "asset_pins_sha256": digest({k: v for k, v in launch["pins"].items() if k != "disk"}),
                      "private_key_commitment": sha256(b"p0-private-commitment" + secret).hexdigest()}
            ledger = Ledger(root, config, planned_jobs(queue, track, args.smoke),
                            max_blobs=len(queue["a1"]) * len(track_a.A3_CONDITIONS) if track == "A" else 0)
            ledger.progress("running", phase="loading_models")
            print(f"{timestamp()} {track=} {uuid=} pid={os.getpid()} {len(ledger.completed)=}", flush=True)
            import torch
            require(torch.cuda.device_count() == 1, "Expected exactly one UUID visible to CUDA")
            capability = torch.cuda.get_device_properties(0)
            require(capability.total_memory >= 24000 * 2**20, "GPU is below the 24 GiB operating profile")
            ms = build_runtime(pc)
            panel = Panel(ms, ledger, pc, weights, q, source, secret, args.archive)
            started = time()
            if track == "A":
                result = track_a.run(panel, queue, cal, smoke=args.smoke)
            else:
                result = track_b.run(panel, queue, cal, smoke=args.smoke)
            ledger.complete({"track": track, "smoke": args.smoke, "device_uuid": uuid, "pid": os.getpid(),
                             "torch_gpu_name": capability.name, "total_seconds": time() - started, "oom": 0,
                             "nonfinite_metrics": 0, "code": launch["code"], "progress_time": timestamp(),
                             "protocol_sha256": PROTOCOL_SHA, "purifier": ms.purifier_metadata,
                             "disk": assets.disk_receipt(), **result})
        except BaseException as exc:
            if ledger is not None:
                ledger.fail(exc)
            else:
                replace(root / f"TRACK_{track}_FAILED",
                        {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "time": timestamp()})
            raise


def start_worker(track, smoke, args):
    uuid = assets.GPU["A" if smoke else track]
    env = assets.environment(uuid)
    root = file_scope(track, smoke)
    owned_scope(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in assets.CACHE_VARS:
        Path(env[name]).mkdir(parents=True, exist_ok=True, mode=0o700)
    pid_file = root / "pid.json"
    if pid_file.exists():
        prior = read(pid_file)["pid"]
        require(not Path(f"/proc/{prior}").exists(), f"Existing live PID {prior} in {pid_file}")
    command = ["nohup", str(assets.PYTHON), "-u", "-m", MODULE, "worker", "--track", track,
               "--archive", str(args.archive), "--commit", args.commit]
    if smoke:
        command.append("--smoke")
    with (root / "stdout.log").open("ab") as stdout, (root / "stderr.log").open("ab") as stderr:
        process = subprocess.Popen(command, env=env, cwd=assets.ROOT, stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr, start_new_session=True)
    receipt = {"pid": process.pid, "uuid": uuid, "time": timestamp(), "scope": str(root), "command": command[1:]}
    replace(pid_file, receipt)
    return process, receipt


def launch(args):
    assets.require_host()
    owned_scope(assets.RUN_ROOT)
    with exclusive(assets.RUN_ROOT / "launcher"):
        code = code_receipt(args.commit)
        smoke = args.action == "smoke"
        if not smoke:
            for track in ("A", "B"):
                root = file_scope(track, True)
                marker = read(root / f"TRACK_{track}_DONE")
                summary = read(root / "summary.json")
                require(marker["run_sha256"] == summary["run_sha256"] and summary["code"] == code
                        and marker["status"] == "complete" and summary["oom"] == summary["nonfinite_metrics"] == 0,
                        f"Invalid Track {track} smoke evidence")
        if smoke:
            gate = preflight("A", True, args.archive)
        else:
            gate = preflight("A", False, args.archive)
            b_gate = preflight("B", False, args.archive)
            gate["errors"].extend(b_gate["errors"])
            gate["pins"].update(b_gate["pins"])
        gate.update(code=code, archive=str(args.archive), smoke=smoke)
        gate_path = assets.RUN_ROOT / ("smoke_launch.json" if smoke else "full_launch.json")
        replace(gate_path, gate)
        require(not gate["errors"], f"Asset preflight failed: {gate['errors']}")
        gate["gpu_idle_receipt"] = assets.gpu_receipt(idle=True)
        gate["disk_before_start"] = assets.disk_receipt()
        replace(gate_path, gate)
        if smoke:
            for track in ("A", "B"):
                assets.gpu_receipt(idle=True)
                assets.disk_receipt()
                process, receipt = start_worker(track, True, args)
                print(json.dumps(receipt), flush=True)
                require(process.wait() == 0, f"Track {track} smoke failed; see {receipt['scope']}")
        else:
            for track in ("A", "B"):
                _, receipt = start_worker(track, False, args)
                print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "smoke", "launch", "worker"))
    parser.add_argument("--track", choices=("A", "B"), default="A")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--commit")
    parser.add_argument("--archive", type=Path, default=assets.ARCHIVE)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight(args.track, args.smoke, args.archive)
        print(json.dumps(result, indent=2))
        return int(bool(result["errors"]))
    if args.action == "worker":
        run_worker(args)
    else:
        launch(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
