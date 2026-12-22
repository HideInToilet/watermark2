"""Evaluate new signings with an independent COCO detector and a human-labelled VSR check."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from experiments import relation_protocol as p
from experiments import run_relation_panel as run
from PIL import Image

import run_region_panel as region
import vsr_data

ROOT = region.ROOT
MODEL = "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
CHECKSUM = "73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e"
LIMIT = 0.5
PASSES = ("draft", "release", "Unsigned")
STAGES = ("vsr", "original", "region")
RENAMES = {"computer keyboard": "keyboard", "computer mouse": "mouse", "tv remote": "remote"}
BASE = region.PRIVATE / "mask"


def plan():
    if os.environ.get("PILOTBIND_REMOTE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run on remote CPU only")
    file = Path(
        os.environ.get("MASK_COCO", Path(os.environ["RESEARCH"]) / "cache/torch/hub/checkpoints" / MODEL)
    )
    if p.sha(file) != CHECKSUM:
        raise ValueError("Mismatch in released model digest")
    intent = p.lock(run.__file__)
    stamp = region.lock()
    meta = dict(
        program=p.sha(__file__),
        intent=intent,
        region=stamp,
        model=MODEL,
        sha256=CHECKSUM,
        score=LIMIT,
        geometry="same declared-axis rule, highest-scoring boxes per class",
        scope="Both object names. No color check. Foreground prompts not provided to the detector.",
        vsr=vsr_data.DIGEST,
        passes=list(PASSES),
        studies=list(STAGES),
        primary="Position: count releases with both objects and supporting direction under Mask R-CNN, plus intersection with five ordinary correct full reads.",
        secondary="VSR positive/negative controls. Both object names in the color pairs. No threshold fitting.",
    )
    lock = region.PUBLIC / "mask_protocol.json"
    if not lock.exists():
        p.save(lock, meta)
    if json.loads(lock.read_bytes()) != meta:
        raise ValueError("Mask protocol drift")
    BASE.mkdir(exist_ok=True)
    return file, p.fingerprint(meta), intent, stamp


def statements(stage, intent, stamp):
    if stage == "vsr":
        home = ROOT / "inputs/vsr"
        rows, _ = vsr_data.read(home)
        for split, idx, name, a, b, direction, _ in rows:
            with Image.open(home / "images" / name) as im:
                yield idx, split, im.convert("RGB"), [a, b], direction
        return
    base = stage == "original"
    for tag in region.ARMS:
        wanted = set(region.ids(tag))
        groups = p.groups() if base else region.groups(tag)
        for group in groups:
            if not wanted.intersection(group):
                continue
            for task in PASSES:
                path = (run.path if base else region.cache)(task, group)
                rgb = run.fetch(path, intent if base else stamp, group)["rgb"]
                for i, x in zip(group, rgb, strict=True):
                    if i not in wanted:
                        continue
                    s = p.intent(i)
                    yield i, task, Image.fromarray(x), [c.cls for c in s.claims], s.relation


class Detector:
    def __init__(self, file):
        import torch
        import torchvision
        from torchvision.models.detection import (
            MaskRCNN_ResNet50_FPN_V2_Weights,
            maskrcnn_resnet50_fpn_v2,
        )

        self.t = torch
        self.v = torchvision
        self.net = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
        self.net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
        self.net.eval()
        weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.pre = weights.transforms()
        self.categories = weights.meta["categories"]
        print("detector ready", torch.__version__, torchvision.__version__, flush=True)

    def observe(self, image):
        with self.t.inference_mode():
            result = self.net([self.pre(image)])[0]
        cat = {}
        for idx, box, score in zip(
            result["labels"].tolist(), result["boxes"].tolist(), result["scores"].tolist(), strict=True
        ):
            name = self.categories[idx]
            if name not in cat or cat[name]["score"] < score:
                cat[name] = dict(box=box, score=score)
        return cat


def main(stage):
    file, protocol, intent, stamp = plan()
    if stage == "seal":
        print("locked", protocol, flush=True)
        return
    start = time.monotonic()
    engine = Detector(file)
    result = []
    for idx, task, image, entities, direction in statements(stage, intent, stamp):
        if image.mode != "RGB" or len(set(entities)) != 2:
            raise ValueError("Expected a two-object question")
        px = hashlib.sha256(image.tobytes()).hexdigest()
        key = p.fingerprint([protocol, image.size, px])
        path = BASE / f"{key}.json"
        if not path.exists():
            p.save(path, dict(stamp=protocol, image=px, items=engine.observe(image)))
        read = json.loads(path.read_bytes())
        if read["stamp"] != protocol or read["image"] != px:
            raise ValueError("Unmatched detection")
        names = [RENAMES.get(e, e) for e in entities]
        if set(names) - set(engine.categories):
            raise ValueError("Out-of-vocabulary object")
        entries = [read["items"].get(e) for e in names]
        both = all(q is not None and q["score"] >= LIMIT for q in entries)
        verdict = "NA" if direction == "none" else "INCONCLUSIVE"
        if both and direction != "none":
            axes = p.verify.directions(*[v["box"] for v in entries])
            if direction in axes:
                verdict = "CONFIRMED"
            elif p.code.INVERSE[direction] in axes:
                verdict = "CONTRADICTED"
        result.append(
            dict(i=idx, task=task, image=px, direction=direction, boxes=entries, both=both, axis=verdict)
        )
        n = len(result)
        if n == 1 or n % 40 == 0:
            print(stage, n, round(time.monotonic() - start, 1), flush=True)
    n = 374 if stage == "vsr" else 600
    if len(result) != n or len({(x["i"], x["task"]) for x in result}) != n:
        raise ValueError("Incomplete mask observations")
    dest = region.PUBLIC / f"mask_{stage}.json"
    p.save(dest, dict(stamp=protocol, records=result))
    print("complete", n, p.sha(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=("seal", *STAGES))
    for stage in parser.parse_args().stages:
        main(stage)
