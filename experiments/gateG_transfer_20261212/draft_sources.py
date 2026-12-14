"""Extend the deterministic COCO stream by four sources outside the 404 reserved IDs."""
import hashlib
import sys
from pathlib import Path
import run
from freeze import HERE,D,ASSETS,PANEL,BASE,RAW,SEED,load,pin,digest,check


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
        if len(chosen) == 408:
            break
    prior = load(HERE/"plan.json",run.PLAN)["cohorts"]
    check(chosen[:404]==prior["pilot"]+prior["confirm"] and len(chosen)==408,"Changed caption stream")
    check(len({s["uid"] for s in chosen})==408,"Repeated source")
    return dict(script=digest(Path(__file__)),plan=run.PLAN,offset=404,
                sources=chosen[404:],reprompt_indices=list(range(4)),protocol=shas["protocol"])


if __name__=="__main__":
    run.inspect()
    out = HERE/"draft_sources.json"
    run.publish(out,manifest())
    print(digest(out))
