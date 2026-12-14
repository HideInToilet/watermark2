"""Run a bounded slice of the frozen Gate G sample plan on host 196."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from freeze import HERE, F, check, digest, pin, load

PINS = {
    "plan.json": "f35fbd87263abe3bd80c6d25c83c81d38ba7455d96e3381ededb07b98197efe7",
    "README.md": "e6d241dac70633da82093dbfaf9c6b75c19c4713a7cc9304d2eec739a500cba9",
    "freeze.py": "03a027294c1e21935573b433c9faf24c0a0b8d868b5d3d56fc288b4db201eae9",
    "run.py": "79501ef137c1395575aed3d25c301acc223b8a65ecd0d4fb5de94e74f1412ca7",
    "audit.py": "03f13e81275e8749d179fd0c242ea354c740877a96a275397ce2e95d80d29161",
    "pilot.json": "c930221c7435e03bd0ba85fcb0c34fd5d65fb3680d2cec3473d3a47642227d33",
}
ROOT = HERE / PINS["plan.json"][:16]


def report(*args):
    print(datetime.now(timezone.utc).isoformat(), *args, flush=True)


def authorized(slot):
    for filename, sha in PINS.items():
        pin(HERE / filename, sha)
    pin(F / "schedule.py", "f1290a1d349dbacad2583714824847f910a0efebb42f9ba28644d8bf423811ab")
    sys.path.insert(0, str(F))
    import schedule
    import run
    plan, _, _ = run.inspect()
    check(len(plan["cohorts"]["confirm"]) == 400, "Changed sample size")
    import audit
    expected = load(HERE/"pilot.json", PINS["pilot.json"])
    check(audit.audit("pilot",ROOT) == expected, "Pilot audit failed")
    return schedule.ALL[slot]


def idle(slot, uuid):
    def smi(field):
        return subprocess.check_output(["nvidia-smi","-i",uuid,field,"--format=csv,noheader,nounits"],
                                       text=True, timeout=20).strip()
    physical, mem, util = map(int, smi("--query-gpu=index,memory.used,utilization.gpu").split(","))
    check(physical==slot, "UUID mismatch")
    return mem <= 50 and util == 0 and not smi("--query-compute-apps=pid")


def assignment(slot, start=0, stop=16):
    """The exclusive upper bound applies across all cards together."""
    check(slot in range(4) and 0 <= start < stop <= 400, "Invalid sample interval")
    return range(start + (slot-start) % 4, stop, 4)


def main(slot, dry, start, stop):
    import fcntl
    indices = assignment(slot, start, stop)
    os.umask(0o077)
    check(Path.cwd() == HERE, "Run from experiment directory")
    uuid = authorized(slot)
    report("validated", slot, uuid, digest(Path(__file__)), "interval", start, stop)
    if dry:
        report("idle", idle(slot,uuid))
        return
    handle = (ROOT / f"worker-{slot}.lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for i in indices:
        result = ROOT / "confirm" / str(i) / "result.json"
        if result.is_file():
            doc = json.loads(result.read_bytes())
            d = doc["identity"]
            check((d["index"], d["slot"], d["plan"], d["code"], d["cohort"]) ==
                  (i,slot,PINS["plan.json"],PINS["run.py"],"confirm") and len(doc["rows"])==12,
                  "Checkpoint mismatch")
            report("already recorded",i,digest(result))
            continue
        while not idle(slot,uuid):
            report("waiting for idle GPU",slot)
            time.sleep(120)
        check(shutil.disk_usage(HERE).free > 5*1024**3, "Insufficient free disk")
        for filename, sha in PINS.items():
            pin(HERE/filename,sha)
        report("start",i)
        log = ROOT / f"unit-{i}-{time.time_ns()}.log"
        with log.open("x") as out:
            subprocess.run([sys.executable,"-u","run.py","--slot",str(slot),"--cohort","confirm",
                            "--index",str(i)],check=True,stdout=out,stderr=subprocess.STDOUT)
        report("recorded",i,digest(result))
    report("COMPLETE",slot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot",required=True,type=int,choices=range(4))
    parser.add_argument("--start",type=int,default=0,help="First global index")
    parser.add_argument("--stop",type=int,default=16,help="Exclusive global limit across all four cards")
    parser.add_argument("--dry",action="store_true")
    args = parser.parse_args()
    main(args.slot,args.dry,args.start,args.stop)
