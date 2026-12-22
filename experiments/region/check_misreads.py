"""Check whether a false but readable declaration could meet mandatory localization conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os

from claimbind.verifier_v5 import VerifierThresholdsV5
from experiments import relation_protocol as p
from experiments import run_relation_panel as run
from PIL import Image

import run_conditional as cond


def detector():
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    class CPUDetector:
        detect_class = p.verifier.GroundedClaimEngine.detect_class

        def __init__(self):
            self.torch = torch
            self.device = torch.device("cpu")
            asset = os.environ["GDINO"]
            self.gdino_proc = AutoProcessor.from_pretrained(asset, local_files_only=True)
            self.gdino = (
                AutoModelForZeroShotObjectDetection.from_pretrained(asset, local_files_only=True)
                .to(self.device)
                .eval()
            )

    return CPUDetector()


def required(engine, img, statement):
    limit = VerifierThresholdsV5().min_box_score
    result = []
    for item in statement.claims:
        if item.kind == "count":
            result.append(dict(kind="count", scores=None, possible=True))
            continue
        boxes = engine.detect_class(img, item.cls, box_thr=0.12)
        scores = [b["score"] for b in boxes]
        result.append(dict(kind=item.kind, scores=scores, possible=any(v >= limit for v in scores)))
    return result


def study(stage):
    meta, tag = cond.plan()
    old = stage == "original"
    batches = p.groups() if old else [g for a in cond.region.ARMS for g in cond.region.groups(a)]
    stamp = meta["intent" if old else "region"]
    model = None
    out = []
    for g in batches:
        data = json.loads((cond.PRIVATE / f"{stage}-{g[0]:03d}.json").read_bytes())
        if data["stamp"] != tag:
            raise ValueError("Changed receiver")
        for record in data["records"]:
            i, t = record["i"], record["task"]
            for m, result in record["read"]["variants"].items():
                value = result["payload"]
                if value is None or value == p.code.rank(p.intent(i)):
                    continue
                which = "Clean" if t == "WrongKey" else t
                path = run.path(which, g) if old else cond.region.cache("query-" + which, g)
                q = run.fetch(path, stamp, g)
                image = Image.fromarray(q["rgb"][g.index(i)])
                z = q["latent"][g.index(i)]
                if (
                    record["image"] != run.pixel(image)
                    or record["inversion"] != hashlib.sha256(z.tobytes()).hexdigest()
                ):
                    raise ValueError("Changed query")
                key = p.keygroup(i)
                if t == "WrongKey":
                    key = (key + 1) % (1 + p.keygroup(p.N - 1))
                if cond.decode(p.issuer(key), z) != record["read"]:
                    raise ValueError("Different payload")
                if model is None:
                    model = detector()
                out.append(
                    dict(
                        i=i,
                        task=t,
                        method=m,
                        image=record["image"],
                        checks=required(model, image, p.code.unrank(value)),
                    )
                )
    dst = cond.PUBLIC / f"localization_{stage}.json"
    p.save(
        dst,
        dict(
            stamp=tag,
            source=p.sha(__file__),
            study=stage,
            transport=p.sha(cond.PUBLIC / f"{stage}.csv"),
            limit=VerifierThresholdsV5().min_box_score,
            decisions=out,
        ),
    )
    print("checked", len(out), p.sha(dst), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=cond.STUDIES)
    study(cli.parse_args().stage)
