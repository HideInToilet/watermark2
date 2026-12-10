"""One read-only inspection of the exact P0-owned Track A and Track B processes."""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re

from .assets import GPU, RUN_ROOT, disk_receipt, gpu_receipt, require_host
from .ledger import read
from .protocol import require

ERROR_PATTERN = re.compile(r"Traceback|CUDA out of memory|OutOfMemoryError|nonfinite|^Error[: ]", re.I | re.M)


def tail(path, max_bytes=16384):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - max_bytes))
        return stream.read().decode(errors="replace")


def observe():
    require_host()
    now = datetime.now().astimezone()
    devices = gpu_receipt(idle=False)
    result = {"checked_at": now.isoformat(timespec="seconds"), "disk": disk_receipt(), "tracks": {}}
    for track, uuid in GPU.items():
        root = RUN_ROOT / "full" / track
        receipt = read(root / "pid.json")
        pid = receipt["pid"]
        require(type(pid) is int and pid > 1 and receipt["uuid"] == uuid, "Invalid recorded process identity")
        proc = Path(f"/proc/{pid}")
        progress = root / "progress.json"
        record = read(progress) if progress.exists() else None
        eta = None
        if record and record["status"] == "running" and record["completed"]:
            elapsed = (now - datetime.fromisoformat(receipt["time"])).total_seconds()
            remaining = (record["expected"] - record["completed"]) * elapsed / record["completed"]
            eta = (now + timedelta(seconds=remaining)).isoformat(timespec="seconds")
        live = proc.exists() and proc.stat().st_uid == os.getuid()
        if live:
            cmd = (proc / "cmdline").read_bytes().split(b"\0")
            require(cmd[:-1] == [os.fsencode(s) for s in receipt["command"]], f"Wrong command for recorded PID {pid}")
            env = (proc / "environ").read_bytes().split(b"\0")
            require(os.fsencode(f"CUDA_VISIBLE_DEVICES={uuid}") in env, f"Wrong GPU binding for PID {pid}")
        log = root / "stdout.log"
        err = root / "stderr.log"
        stdout, stderr = tail(log), tail(err)
        marker_states = [m for m in ("DONE", "FAILED") if (root / f"TRACK_{track}_{m}").is_file()]
        latest_activity = datetime.fromtimestamp(max(log.stat().st_mtime, err.stat().st_mtime,
                                                     progress.stat().st_mtime if record else 0),
                                                 tz=now.tzinfo)
        result["tracks"][track] = {"pid": pid, "owned_pid_live": live, "gpu_receipt": devices[track],
                                   "pid_has_cuda_context": pid in devices[track]["compute_pids"],
                                   "progress": record, "stdout_path": str(log), "stderr_path": str(err),
                                   "latest_activity": latest_activity.isoformat(timespec="seconds"),
                                   "error_lines_in_log_tails": [line for line in (stdout + "\n" + stderr).splitlines()
                                                                if ERROR_PATTERN.search(line)],
                                   "markers": marker_states, "eta": eta,
                                   "eta_method": "Completion rate since start, sensitive to job mix and initial load"}
    return result


if __name__ == "__main__":
    print(json.dumps(observe(), indent=2))
