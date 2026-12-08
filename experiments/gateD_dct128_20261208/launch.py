"""Resume the two detached Gate D confirmation pipelines from verified custody."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys

from reconcile import load_release, verify_recovery
from protocol import BLOCKS_BY_GPU
from smoke import ROOT, SERVER_ROOT


def nvidia(uuids, option):
    args = ["nvidia-smi", "-i", ",".join(uuids), option, "--format=csv,noheader,nounits"]
    return subprocess.check_output(args, text=True).strip()


def idle(uuids):
    stats = nvidia(uuids, "--query-gpu=uuid,utilization.gpu,memory.used")
    actual = {line.split(",")[0].strip(): tuple(v.strip() for v in line.split(",")[1:]) for line in stats.splitlines()}
    if set(actual) != set(uuids) or any(v[0] != "0" for v in actual.values()) or nvidia(uuids, "--query-compute-apps=gpu_uuid,pid"):
        raise RuntimeError(f"Recovery requires both authorized GPUs to be idle. Current telemetry: {stats}")


def main():
    import fcntl
    from gateC_core import SERVER196_AUTHORIZED_UUIDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--recovery-sha256", required=True)
    parser.add_argument("--pushed-commit", required=True)
    args = parser.parse_args()
    if (ROOT != SERVER_ROOT or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not re.fullmatch(r"[0-9a-f]{40}", args.pushed_commit)
            or any(os.environ.get(k) != "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))):
        parser.error("Launch requires CPU-only offline preflight on server 196 with a pushed commit")
    with (ROOT / ".confirm-launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        load_release(ROOT, args.release_sha256)
        verify_recovery(ROOT, args.release_sha256, args.recovery_sha256)
        if SERVER196_AUTHORIZED_UUIDS.keys() != BLOCKS_BY_GPU.keys():
            raise RuntimeError("Recovery assignment and GPU policy differ")
        idle(tuple(SERVER196_AUTHORIZED_UUIDS.values()))
        from stageC1_confirm100_runner import SD15_HUB

        if not any(SD15_HUB.glob("*/model_index.json")):
            raise FileNotFoundError("No offline SD 1.5 snapshot for the Reprompt panel")
        destination = ROOT / "confirm128"
        logs = destination / "logs"
        if list(logs.glob("GPU*_ALL_DONE")):
            raise RuntimeError("Recovery expects an incomplete run without completion markers")
        if any((destination / f"gpu{i}/tripwire_appD_dinov2_128").exists() for i in BLOCKS_BY_GPU):
            raise RuntimeError("Recovery expects the initial DCT handoff before AppD is prepared")
        resumed = logs / f"resume_{args.recovery_sha256[:12]}"
        resumed.mkdir(mode=0o700)
        jobs = {}
        for i, uuid in SERVER196_AUTHORIZED_UUIDS.items():
            wrapper = resumed / f"run_gpu{i}.sh"
            args_list = [sys.executable, "-B", "-u", str(ROOT / "confirm.py"), "--gpu-slot", str(i),
                         "--release-sha256", args.release_sha256, "--recovery-sha256", args.recovery_sha256]
            with wrapper.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(f"#!/bin/sh\nset -eu\nexport CUDA_VISIBLE_DEVICES={uuid}\n"
                             "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false\n"
                             f"exec {shlex.join(args_list)}\n")
        for i in BLOCKS_BY_GPU:
            with (resumed / f"gpu{i}.log").open("xb") as out:
                job = subprocess.Popen(["nohup", "sh", str(resumed / f"run_gpu{i}.sh")], cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=out, stderr=out, start_new_session=True)
            jobs[str(i)] = job.pid
        launched = {"pid_by_gpu": jobs, "commit": args.pushed_commit, "release_sha256": args.release_sha256,
                    "recovery_sha256": args.recovery_sha256, "logs": str(resumed)}
        status = resumed / "launch.json"
        with status.open("x", encoding="utf-8") as stream:
            json.dump(launched, stream, indent=2)
        print(json.dumps(launched), flush=True)


if __name__ == "__main__":
    main()
