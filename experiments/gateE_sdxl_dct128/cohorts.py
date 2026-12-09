"""Create and verify the SDXL queue without loading any model or weights."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from PIL import Image

from ..gateC_confirm_20261203.stageC2_pgd_pc import file_sha256
from ..gateD_dct128_20261208 import manifest as gate_d
from .protocol import (BLOCKS, BLOCK_SIZE, GATE_D_SHA, PREREGISTRATION, PROTOCOL_SHA,
                       SELECTION, SPLITS, read, require, require_sha)


def seed_for(*parts):
    key = ":".join(map(str, (SELECTION, *parts)))
    return int.from_bytes(sha256(key.encode()).digest()[:8], "big") & (2**63 - 1)


def gate_d_path():
    return Path(gate_d.__file__).with_name("frozen_manifest.json")


def pinned_read(path, digest, label):
    require_sha(digest, label)
    require(file_sha256(path) == digest, f"{label}: SHA-256 mismatch")
    return read(path)


def exclusion_inputs(val, train, gate_c, gate_c_protocol):
    frozen_d = pinned_read(gate_d_path(), GATE_D_SHA, "Gate D manifest")
    pins = frozen_d["inputs_sha256"]
    source_paths = {"val": val, "train": train, "gate_c": gate_c, "protocol": gate_c_protocol}
    docs = {name: pinned_read(path, pins[name], name) for name, path in source_paths.items()}
    require({name: len(rows) for name, rows in frozen_d["cohorts"].items()} == gate_d.SPLITS,
            "Incomplete Gate D exclusion manifest")
    ids, texts, hashes = gate_d.exclusions(docs["gate_c"], docs["protocol"])
    fingerprints = set()
    for rows in frozen_d["cohorts"].values():
        for row in rows:
            ids.add(row["uid"])
            texts.add(gate_d.normalize(row["prompt"]))
            hashes.add(row["sha256"])
            fingerprints.add(int(row["dhash64"], 16))
    return docs, {**pins, "gate_d": GATE_D_SHA}, ids, texts, hashes, fingerprints


def inventory(val, images):
    files = {r["id"]: r["file_name"] for r in val["images"]}
    require(len(files) == len(val["images"]) == 5000 and all(
        type(uid) is int and uid >= 0 and name == f"{uid:012d}.jpg" for uid, name in files.items()),
        "Expected complete COCO val2017 ID inventory")
    actual = {p.name for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    require(actual == set(files.values()), "COCO val2017 filenames differ from the pinned captions")
    return files


def photo(path):
    require(path.is_file() and path.resolve().parent == path.parent.resolve(), f"Unsafe COCO path {path}")
    with Image.open(path) as image:
        require(image.format == "JPEG", f"Invalid COCO JPEG {path.name}")
        image.load()
    return file_sha256(path), gate_d.photo_fingerprint(path)


def freeze(val, train, images, gate_c, gate_c_protocol):
    docs, pins, ids, texts, excluded_hashes, excluded_fingerprints = exclusion_inputs(val, train, gate_c, gate_c_protocol)
    files = inventory(docs["val"], images)
    hashes, fingerprints = set(excluded_hashes), set(excluded_fingerprints)
    fingerprints.update(photo(images / files[uid])[1] for uid in sorted(ids & files.keys()))
    train_text = {gate_d.normalize(row["caption"]) for row in docs["train"]["annotations"]}
    captions = defaultdict(list)
    for row in docs["val"]["annotations"]:
        uid, prompt = row["image_id"], row["caption"].strip()
        if uid not in ids and gate_d.normalize(prompt) not in train_text:
            captions[uid].append((row["id"], prompt))
    near_text = gate_d.CaptionIndex(texts)
    ordered = iter(sorted(captions, key=lambda uid: (seed_for("cohort", uid), uid)))
    cohorts = {}
    for name, count in SPLITS.items():
        rows = []
        for uid in ordered:
            candidate = next(((cid, text) for cid, text in sorted(captions[uid])
                              if not near_text.conflicts(gate_d.normalize(text))), None)
            if candidate is None:
                continue
            digest, dhash = photo(images / files[uid])
            if digest in hashes or any((dhash ^ fp).bit_count() <= gate_d.NEAR_IMAGE_BITS for fp in fingerprints):
                continue
            cid, text = candidate
            rows.append({"uid": uid, "caption_id": cid, "dataset": "COCO", "prompt": text,
                         "file_name": files[uid], "sha256": digest, "dhash64": f"{dhash:016x}",
                         "seed": seed_for("generation", uid), "sibling_seed": seed_for("sibling", uid)})
            hashes.add(digest)
            fingerprints.add(dhash)
            near_text.add(gate_d.normalize(text))
            if len(rows) == count:
                break
        require(len(rows) == count, f"Insufficient independent COCO rows for {name} ({len(rows)}/{count})")
        cohorts[name] = rows
    result = {"preregistration": PREREGISTRATION, "preregistration_sha256": PROTOCOL_SHA,
              "inputs_sha256": pins, "cohorts": cohorts, "confirm_blocks": confirm_blocks(cohorts)}
    validate(result, images)
    return result


def confirm_blocks(cohorts):
    chunks = tuple(zip(cohorts["confirm32"], cohorts["cross_covers32"], cohorts["reprompt32"]))
    return [{"block": block, "pairs": [dict(uid=r["uid"], cover_uid=c["uid"], reprompt_uid=p["uid"])
            for r, c, p in chunks[block * BLOCK_SIZE:(block + 1) * BLOCK_SIZE]]} for block in range(BLOCKS)]


def validate(queue, images=None):
    frozen_d = pinned_read(gate_d_path(), GATE_D_SHA, "Gate D manifest")
    require(queue["preregistration"] == PREREGISTRATION and queue["preregistration_sha256"] == PROTOCOL_SHA,
            "Preregistered design mismatch")
    require(queue["inputs_sha256"] == {**frozen_d["inputs_sha256"], "gate_d": GATE_D_SHA},
            "Frozen exclusion inputs mismatch")
    cohorts = queue["cohorts"]
    require({name: len(rows) for name, rows in cohorts.items()} == SPLITS, "Incomplete SDXL queue")
    drows = [r for rows in frozen_d["cohorts"].values() for r in rows]
    gate_d.verify_disjoint(cohorts, {r["uid"] for r in drows}, {gate_d.normalize(r["prompt"]) for r in drows},
                           {r["sha256"] for r in drows})
    dphotos = [int(r["dhash64"], 16) for r in drows]
    for rows in cohorts.values():
        for row in rows:
            uid = row["uid"]
            require_sha(row["sha256"], f"COCO {uid}")
            require(row["dataset"] == "COCO" and row["file_name"] == f"{uid:012d}.jpg"
                    and type(row["caption_id"]) is int and row["caption_id"] > 0
                    and row["seed"] == seed_for("generation", uid) and row["sibling_seed"] == seed_for("sibling", uid)
                    and row["seed"] != row["sibling_seed"], f"Invalid SDXL identity {uid}")
            fingerprint = int(row["dhash64"], 16)
            require(row["dhash64"] == f"{fingerprint:016x}" and 0 <= fingerprint < 2**64 and not any(
                (fingerprint ^ prior).bit_count() <= gate_d.NEAR_IMAGE_BITS for prior in dphotos),
                f"Gate D near-duplicate or invalid fingerprint {uid}")
            if images is not None:
                require(photo(images / row["file_name"]) == (row["sha256"], fingerprint), f"COCO image changed: {uid}")
    require(queue["confirm_blocks"] == confirm_blocks(cohorts), "SDXL key block pairings changed")
    return cohorts
