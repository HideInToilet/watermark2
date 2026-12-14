"""Freeze unseen MS-COCO train2017 captions and a DCT-trained rule before generation."""
import hashlib
import json
from pathlib import Path
import sys

BASE = Path("/data/liyanlei/watermark2_exp")
D = BASE / "gateD"
F = BASE / "gateF_trajectory_20261212"
ASSETS = BASE / "gateC_assets/protocol"
RAW = Path("/data/liyanlei/genstego_sota_assets/datasets/coco2017/raw")
PANEL = BASE / "p1_coco1k_quality/runs/f21a41e2a7ff/full"
HERE = Path(__file__).resolve().parent
SEED = "GateG-spatial-transfer-train2017-20261212-v1"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path, expected):
    check(digest(path) == expected, f"Changed file {path.name}")
    return path


def load(path, expected):
    return json.loads(pin(path, expected).read_bytes())


def manifest():
    pin(D / "manifest.py", "1b8a691f1ca0f557820ba94f4902c74fdaa0283c22e50ae7acbef5bd7357b406")
    sys.path.insert(0, str(D))
    import manifest as m
    d = load(D / "frozen_manifest.json", "10778ba656f22eac4921be21348fbe561c59e60818dd8bee83df0b957981ec98")
    e = load(BASE / "gateE_sdxl_dct128/inputs/queue.json",
             "c8b7f52f29a1a9c3ab8cc539803b11bcfbe248e6af3e9c3fa93089ac85ff3d92")
    panel = load(PANEL / "manifest.json", "d23e21d3c01d7ca68a735efb6508e1cef42fcf1ecb7f60a24ede01a4238efeb4")
    shas = d["inputs_sha256"]
    c = load(ASSETS / "gateC_manifest_v1.json", shas["gate_c"])
    proto = load(ASSETS / "protocol.json", shas["protocol"])
    extra = [row for archive in (d,e) for block in archive["cohorts"].values() for row in block]
    proto["sources"].extend(dict(dataset="COCO", image_id=r["uid"], prompt=r["prompt"],
                                 file_sha256=r["sha256"]) for r in extra)
    proto["sources"].extend(dict(dataset="COCO", image_id=r["image_id"], prompt=r["prompt"],
                                 file_sha256=r["reference_sha256"]) for r in panel["coco"]["rows"])
    val = load(RAW / "annotations/captions_val2017.json", shas["val"])
    train = load(RAW / "annotations/captions_train2017.json", shas["train"])
    ids, text, _ = m.exclusions(c, proto)
    ids.update(r["uid"] for r in extra)
    ids.update(r["image_id"] for r in panel["coco"]["rows"])
    ids.update(r["id"] for r in val["images"])
    text.update(m.normalize(r["caption"]) for r in val["annotations"])
    seen = m.CaptionIndex(text)
    available = {r["id"] for r in train["images"]} - ids
    ordered = sorted(available, key=lambda i: hashlib.sha256(f"{SEED}:{i}".encode()).digest())
    pool = {i: [] for i in ordered[:4096]}
    for annotation in train["annotations"]:
        if annotation["image_id"] in pool:
            pool[annotation["image_id"]].append(annotation)
    chosen = []
    for uid, rows in pool.items():
        for x in sorted(rows, key=lambda r: r["id"]):
            caption = m.normalize(x["caption"])
            if seen.conflicts(caption):
                continue
            seen.add(caption)
            chosen.append(dict(uid=uid, dataset="COCO", split="train2017", caption_id=x["id"],
                               prompt=x["caption"].strip()))
            break
        if len(chosen) == 404:
            break
    chosen_ids = {r["uid"] for r in chosen}
    check(len(chosen_ids) == 404 and not chosen_ids & ids, "Prompt source overlap")
    return {"seed": SEED, "cohorts": {"pilot": chosen[:4], "confirm": chosen[4:]},
            "train_sha": shas["train"], "val_sha": shas["val"], "excluded_ids": len(ids),
            "excluded_unique_prompts": len(text), "available_ids": len(available)}


def rule():
    pin(F / "carrier_only.py", "42ccee4f879848ea8ae170f216fc3160c3a95dd9ce6e2a35a717bd2c8c911bcf")
    sys.path.insert(0, str(F))
    import carrier_only as t
    from panel import params
    params()
    d, hashes = t.e.load(False)
    check(hashes == load(F / "results.json",
        "3f9b9740eb3ce198da1cafd2486ed589fc37d7cfae64ed83b21761f8db509088")["files"], "F inputs changed")
    cal = d["cal",0,"clean"]
    a, ah = t.a.spatial(True)
    check(len(a["cal",0,"clean"]) == 50, "AppD calibration")
    result = {}
    for mode in ("two_state", "spectrum", "trajectory_unkeyed", "trajectory", "terminal"):
        w = t.fit(d, mode)
        result[mode] = dict(coefficients=w.tolist(), source_min=t.e.threshold(t.score(cal,mode,w),50),
            target_min=t.e.threshold(t.score(a["cal",0,"clean"],mode,w),50))
    return dict(primary="two_state", calibration="target_min", readouts=result,
                target_cal_sha=ah["cal_0_clean.json"], source_cal_sha=hashes["cal_0_clean.json"])


if __name__ == "__main__":
    check(HERE == BASE / "gateG_transfer_20261212", "Server 196 only")
    doc = manifest()
    doc["rule"] = rule()
    doc["code_sha"] = digest(Path(__file__))
    with open(HERE / "plan.json", "x") as file:
        json.dump(doc, file, sort_keys=True, allow_nan=False, indent=2)
    print(digest(HERE / "plan.json"))
