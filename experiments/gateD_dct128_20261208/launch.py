"""Launch exactly one detached Gate D confirmation pipeline per authorized GPU."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

from reconcile import load_release
from smoke import ROOT, SERVER_ROOT, SLOTS


def nvidia(option):
    args = ["nvidia-smi", "-i", ",".join(SLOTS), option, "--format=csv,noheader,nounits"]
    return subprocess.check_output(args, text=True).strip()


def idle():
    stats = nvidia("--query-gpu=uuid,utilization.gpu,memory.used")
    actual = {line.split(",")[0].strip(): tuple(v.strip() for v in line.split(",")[1:]) for line in stats.splitlines()}
    if set(actual) != set(SLOTS) or any(v != ("0", "15") for v in actual.values()) or nvidia("--query-compute-apps=gpu_uuid,pid"):
        raise RuntimeError(f"Confirmation requires all four authorized GPUs to be idle. Current telemetry: {stats}")


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--pushed-commit", required=True)
    args = parser.parse_args()
    if (ROOT != SERVER_ROOT or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not re.fullmatch(r"[0-9a-f]{40}", args.pushed_commit)
            or any(os.environ.get(k) != "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))):
        parser.error("Launch requires CPU-only offline preflight on server 196 with a pushed commit")
    with (ROOT / ".confirm-launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        load_release(ROOT, args.release_sha256)
        idle()
        if shutil.disk_usage(ROOT).free < 128 * 2**30:
            raise RuntimeError("Insufficient disk space for complete confirmation")
        from stageC1_confirm100_runner import SD15_HUB

        if not any(SD15_HUB.glob("*/model_index.json")):
            raise FileNotFoundError("No offline SD 1.5 snapshot for the Reprompt panel")
        destination = ROOT / "confirm128"
        destination.mkdir(mode=0o700)
        logs = destination / "logs"
        logs.mkdir()
        jobs = {}
        for i, uuid in enumerate(SLOTS):
            wrapper = ROOT / f"run_gpu{i}.sh"
            args_list = [sys.executable, "-B", "-u", str(ROOT / "confirm.py"), "--gpu-slot", str(i),
                         "--release-sha256", args.release_sha256]
            with wrapper.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(f"#!/bin/sh\nset -eu\nexport CUDA_VISIBLE_DEVICES={uuid}\n"
                             "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false\n"
                             f"exec {shlex.join(args_list)}\n")
        for i in range(len(SLOTS)):
            with (logs / f"gpu{i}.log").open("xb") as out:
                job = subprocess.Popen(["nohup", "sh", str(ROOT / f"run_gpu{i}.sh")], cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=out, stderr=out, start_new_session=True)
            jobs[str(i)] = job.pid
        launched = {"pid_by_gpu": jobs, "commit": args.pushed_commit, "release_sha256": args.release_sha256}
        status = logs / "launch.json"
        with status.open("x", encoding="utf-8") as stream:
            json.dump(launched, stream, indent=2)
        print(json.dumps(launched), flush=True)


if __name__ == "__main__":
    main()
