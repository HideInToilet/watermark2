"""Join the 816 archived records with blind re-reads. Export decisions and crop checks only."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from claim_archive import CACHE, OUT, ROOT, load, sha
from claimbind import object_rank
from rank_archive import D, R, record

DIFF = ("DiffusionRecolor", "DiffusionObjectSwap")


def quantile(items):
    return max(.35, float(np.quantile([x for x in items if x is not None and math.isfinite(x)], .02)))


def order(rows, split):
    ids = {r["id"] for r in rows if r["split"] == split}
    seq = sorted(ids, key=lambda i: hashlib.sha256(f"claim-pairs/1/{i}".encode()).digest())
    prefix = {"test": "S", "cal": "C"}[split]
    return {i: f"{prefix}{j:02d}" for j, i in enumerate(seq, 1)}


def flags(reports, ranks):
    details = []
    for a, item in zip(reports, ranks, strict=True):
        claim, audit = a["claim"], a["audit"]
        kind = item["kind"]
        if kind != claim["type"]:
            raise ValueError("Wrong claim kind")
        if "scores" in item:
            if item["rank"] != object_rank.position(item["scores"], claim["class"]):
                raise ValueError("Mismatched class ranks")
        elif kind != "count" and "matched_box" in audit:
            raise ValueError("Missing crop")
        if kind == "count" and item["exact_count"] != (audit["n_det"] == claim["value"] == audit["vlm_cnt"]):
            raise ValueError("Count disagreement")
        scale = a["scales"]
        extra = (kind == "color" and [s["pad"] for s in scale] == [0., .25]
                 and all(s["top"] == claim["value"] and s["target"] >= .16 for s in scale))
        details.append([kind, audit["status"], item["rank"], item["exact_count"], int(extra)])
    return json.dumps(details, separators=(",", ":"))


def main():
    rows = load()
    blind = [record(r) for r in rows]
    sources = {split: order(rows, split) for split in ("cal", "test")}
    rp = json.loads((D / "protocol.json").read_bytes())
    plan = json.loads((CACHE / "plan.json").read_bytes())
    for name, digest in [("claim_archive.py", plan["code"]), ("claim_replay.py", rp["reader"]),
                         ("rank_archive.py", rp["protocol"]), (object_rank.__file__, rp["check"])]:
        if sha(ROOT / name) != digest:
            raise ValueError("Unexpected protocol digest")
    archived = quantile(r["rho_global"] for r in rows if r["split"] == "cal")
    replay = quantile(q["rho"] for r, q in zip(rows, blind, strict=True) if r["split"] == "cal")
    checks = {}
    for j in range(0, len(rows), 8):
        batch = json.loads((D / f"{j:04}.json").read_bytes())
        if set(batch) != {r["uid"] for r in rows[j:j+8]}:
            raise ValueError("Rank batch mismatch")
        checks.update(batch)
    table = []
    for i, (r, q) in enumerate(zip(rows, blind, strict=True)):
        provenance = json.loads((R / (r["uid"]+".json")).read_bytes())["stamp"]
        if provenance != dict(reader=rp["reader"], image=plan["input"][r["uid"]],
                              z=sha(CACHE / f"{i//2*2:04}.npz")):
            raise ValueError("Image or inversion mismatch")
        task = r["condition"]
        rho = r["rho_global"]
        tau = round(archived, 4) if task in DIFF else archived
        if bool(r["g_pass"]) != (r["detected"] and math.isfinite(rho) and rho >= tau):
            raise ValueError("Archive threshold mismatch")
        table.append(dict(source=sources[r["split"]][r["id"]], task=task,
                          old_det=int(r["detected"]), old_g=int(r["g_pass"]), old_crc=int(r["crc_ok"]),
                          old_full=int(r["full_pass"]), detected=int(q["detected"]),
                          rho=q["rho"], crc=int(q["crc_ok"]), flips=q["flips"],
                          details=flags(q["reports"], checks[r["uid"]])))
    table.sort(key=lambda x: (x["source"], x["task"]))
    dest = OUT / "replay.csv"
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    metadata = dict(input_sha256=sha(CACHE / "plan.json"), backend=plan["version"], batch=plan["batch"],
                    steps=plan["steps"], export=sha(Path(__file__)), ranks=rp, archive_threshold=archived,
                    replay_threshold=replay, rows=len(rows), observations=sha(dest),
                    inputs=dict(Counter(r["split"] for r in rows)))
    (OUT / "replay_protocol.json").write_text(json.dumps(metadata, sort_keys=True, indent=2)+"\n")
    print(len(table), sha(dest), archived, replay)


if __name__ == "__main__":
    main()
