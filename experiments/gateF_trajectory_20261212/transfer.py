"""Transfer a fixed veto to the full-spatial Appendix D implementation."""
import argparse
import json
import os
from pathlib import Path
import sys

import evaluate as e
import panel
import probe as p
import schedule

PIN = "f8e715ffc14d986f867245fabc755dbf7852ae4d6d9cfc58c054796f269a2b99"
ROOT = panel.HERE / ("transfer_" + p.digest(Path(__file__))[:16])


def jobs(slot):
    if slot == 0:
        yield "cal", 0, "clean", list(range(50))
    for cond in p.CONDITIONS:
        for b in (slot, slot + 4):
            yield "D", b, cond, list(range(16))


def folder(cohort, b):
    if cohort == "cal":
        return p.C / "cal50/arms" / e.APPD
    return p.D / f"confirm128/gpu{2+b%2}" / e.APPD / f"confirm100/block_{b}/arms" / e.APPD


def worker(slot, stage):
    os.umask(0o077)
    e.require(sys.platform == "linux" and panel.HERE == p.BASE / "gateF_trajectory_20261212", "196 required")
    p.pin(Path(panel.__file__), PIN)
    _, cutoff, pj = panel.params()
    os.environ["CUDA_VISIBLE_DEVICES"] = schedule.ALL[slot]
    sys.path.insert(0, str(p.D / "gatec_compat"))
    p.pin(p.D / "gatec_compat/gateC_core.py",
          "6e51cc115486e1929a717e192b6a9149bf01500a8a97f14b23aa7fc499b0097a")
    import gateC_core
    gateC_core.SERVER196_AUTHORIZED_UUIDS = schedule.ALL.copy()
    p.SLOTS = schedule.ALL.copy()
    core, c1 = p.bind(slot)
    channel = c1.make_channel_c1(e.APPD)
    ms = c1.ModelSuite(load_dinov2=True, load_lpips=False)
    ROOT.mkdir(exist_ok=True)
    for cohort, b, cond, positions in jobs(slot):
        first = cond in ("clean", *p.IMPRINT)
        if stage != "all" and (stage == "main") != first:
            continue
        key_path = p.location(cohort, b)[1]
        dest = ROOT / f"{cohort}_{b}_{cond}.json"
        rec = dict(cohort=cohort, block=b, slot=slot, condition=cond, key_sha=p.digest(key_path),
                   code_sha=p.digest(Path(__file__)), panel_sha=PIN)
        if dest.exists():
            old = p.read(dest)
            e.require([r["pos"] for r in old.pop("rows")] == positions and rec == old, "Checkpoint mismatch")
            continue
        key = core.BlindGSPP.load(key_path, use_fast_gf2=True)
        inputs = p.inputs(c1, folder(cohort, b), cohort, cond, positions)
        rows = []
        for start in range(0, len(inputs), 8):
            batch = inputs[start:start+8]
            images = [x[1] for x in batch]
            bits = ms.encode_dinov2_128(images)
            paths = p.trajectory(ms, images)
            for (i, _, rgb), bit, states in zip(batch, bits, paths, strict=True):
                feat = panel.appd(core, key, channel, states, bit, pj, cutoff)
                rows.append(dict(pos=i, rgb=rgb, **feat))
        tmp = dest.with_suffix(".tmp")
        with tmp.open("x") as f:
            json.dump(dict(rec, rows=rows), f, allow_nan=False)
        os.link(tmp, dest)
        tmp.unlink()
        print(dest.name, len(rows), flush=True)
    print("COMPLETE", slot, stage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", type=int, choices=schedule.ALL, required=True)
    parser.add_argument("--stage", choices=("main", "remaining", "all"), required=True)
    args = parser.parse_args()
    worker(args.slot, args.stage)
