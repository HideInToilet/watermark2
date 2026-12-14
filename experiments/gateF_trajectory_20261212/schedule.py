"""Schedule the fixed probe across 196's four UUIDs. Reuse complete probe rows."""
from pathlib import Path
import argparse
import os
import sys

import probe

PIN = "0185722e0c9deb834f1cfc0645d02dcfabf29007512543f005cc5783c9b9e73f"
ALL = {0: "GPU-71ab6141-d73f-bb46-c691-043588feffa4", 1: "GPU-de8df596-f835-cf49-ff24-97ac7e6e2a09",
       **probe.SLOTS}
ORIGINAL = probe.tasks


def scheduled(slot):
    for key, block, cond, positions in ORIGINAL(2 + slot % 2):
        owner = 2 + block % 2 if key == "D" and probe.CONDITIONS.index(cond) >= 15 else block % 2
        if key == "cal":
            owner = 2
        elif key == "C":
            owner = 3
        if slot == owner:
            yield key, block, cond, positions


def missing(slot):
    root = probe.BASE / "gateF_trajectory_20261212" / PIN[:16]
    for key, block, cond, positions in scheduled(slot):
        path = root / f"{key}_{block}_{cond}.json"
        if not path.exists():
            yield key, block, cond, positions
            continue
        doc = probe.read(path)
        if (doc["code_sha"], doc["cohort"], doc["block"], doc["condition"], doc["slot"],
                [r["pos"] for r in doc["rows"]]) != (PIN, key, block, cond, slot, positions):
            raise ValueError(f"Checkpoint mismatch {path}")
        print("Verified checkpoint identity", path.name, flush=True)


def main(slot):
    probe.pin(Path(probe.__file__), PIN)
    if not probe.BASE.is_dir() or sys.platform != "linux":
        raise RuntimeError("Server 196 required")
    os.environ.update(CUDA_VISIBLE_DEVICES=ALL[slot], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(probe.D / "gatec_compat"))
    probe.pin(probe.D / "gatec_compat/gateC_core.py",
              "6e51cc115486e1929a717e192b6a9149bf01500a8a97f14b23aa7fc499b0097a")
    import gateC_core
    # Gate D ran on all four UUIDs. The shared Gate C module defaults to the last pair.
    gateC_core.SERVER196_AUTHORIZED_UUIDS = ALL.copy()
    probe.SLOTS = ALL.copy()
    probe.tasks = missing
    print("Scheduler", probe.digest(Path(__file__)), flush=True)
    probe.main(slot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", type=int, choices=ALL, required=True)
    main(parser.parse_args().slot)
