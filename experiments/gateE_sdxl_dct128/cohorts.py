"""Create and verify the SDXL queue without loading any model or weights."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from PIL import Image

from ..gateC_confirm_20261203.stageC2_pgd_pc import file_sha256
from ..gateD_dct128_20261208 import manifest as gate_d
from .protocol import (BLOCKS, BLOCK_SIZE, GATE_D_SHA, PREREGISTRATION, PROTOCOL_SHA,
                       SELECTION, SPLITS, read, require, require_sha)

# The top 56-bit namespace is above every seed in the pinned Gate C/D inputs.
SEED_NAMESPACE = 0x7F00000000000000
SEED_SUFFIX_MASK = (1 << 56) - 1


def seed_for(*parts):
    key = ":".join(map(str, (SELECTION, *parts)))
    return SEED_NAMESPACE | (int.from_bytes(sha256(key.encode()).digest()[:8], "big") & SEED_SUFFIX_MASK)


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
    gate_d.verify_disjoint(cohorts, ids, texts, excluded_hashes)
    frozen_seeds = set().union(*(published_seeds(doc) for doc in
                                 (docs["gate_c"], docs["protocol"], read(gate_d_path()))))
    require(all(seed < SEED_NAMESPACE for seed in frozen_seeds), "Gate C/D seed namespace overlap")
    exclusions = {"excluded_ids": len(ids), "excluded_prompts": len(texts),
                  "excluded_hashes": len(excluded_hashes), "excluded_fingerprints": len(excluded_fingerprints),
                  "largest_published_seed": max(frozen_seeds, default=None), "seed_namespace_min": SEED_NAMESPACE,
                  "shared_ids": 0, "shared_prompts": 0, "shared_hashes": 0, "shared_seeds": 0}
    result = {"preregistration": PREREGISTRATION, "preregistration_sha256": PROTOCOL_SHA,
              "inputs_sha256": pins, "exclusions": exclusions,
              "cohorts": cohorts, "confirm_blocks": confirm_blocks(cohorts)}
    validate(result, images)
    return result


def confirm_blocks(cohorts):
    chunks = tuple(zip(cohorts["confirm32"], cohorts["cross_covers32"], cohorts["reprompt32"]))
    return [{"block": block, "pairs": [dict(uid=r["uid"], cover_uid=c["uid"], reprompt_uid=p["uid"])
            for r, c, p in chunks[block * BLOCK_SIZE:(block + 1) * BLOCK_SIZE]]} for block in range(BLOCKS)]


def published_seeds(value):
    seeds = set()
    if isinstance(value, dict):
        for name, item in value.items():
            if "seed" in name.casefold() and type(item) is int:
                seeds.add(item)
            else:
                seeds.update(published_seeds(item))
    elif isinstance(value, list):
        for item in value:
            seeds.update(published_seeds(item))
    return seeds


def validate(queue, images=None):
    frozen_d = pinned_read(gate_d_path(), GATE_D_SHA, "Gate D manifest")
    require(queue["preregistration"] == PREREGISTRATION and queue["preregistration_sha256"] == PROTOCOL_SHA,
            "Preregistered design mismatch")
    require(queue["inputs_sha256"] == {**frozen_d["inputs_sha256"], "gate_d": GATE_D_SHA},
            "Frozen exclusion inputs mismatch")
    exclusions = queue["exclusions"]
    require(exclusions["seed_namespace_min"] == SEED_NAMESPACE and
            all(exclusions[f"shared_{kind}"] == 0 for kind in ("ids", "prompts", "hashes", "seeds")),
            "Queue exclusion audit failed")
    cohorts = queue["cohorts"]
    require({name: len(rows) for name, rows in cohorts.items()} == SPLITS, "Incomplete SDXL queue")
    drows = [r for rows in frozen_d["cohorts"].values() for r in rows]
    gate_d.verify_disjoint(cohorts, {r["uid"] for r in drows}, {gate_d.normalize(r["prompt"]) for r in drows},
                           {r["sha256"] for r in drows})
    dphotos = [int(r["dhash64"], 16) for r in drows]
    seeds = set()
    for rows in cohorts.values():
        for row in rows:
            uid = row["uid"]
            require_sha(row["sha256"], f"COCO {uid}")
            require(row["dataset"] == "COCO" and row["file_name"] == f"{uid:012d}.jpg"
                    and type(row["caption_id"]) is int and row["caption_id"] > 0
                    and row["seed"] == seed_for("generation", uid) and row["sibling_seed"] == seed_for("sibling", uid)
                    and row["seed"] != row["sibling_seed"], f"Invalid SDXL identity {uid}")
            require(not seeds.intersection((row["seed"], row["sibling_seed"])), f"Repeated SDXL seed {uid}")
            seeds.update((row["seed"], row["sibling_seed"]))
            fingerprint = int(row["dhash64"], 16)
            require(row["dhash64"] == f"{fingerprint:016x}" and 0 <= fingerprint < 2**64 and not any(
                (fingerprint ^ prior).bit_count() <= gate_d.NEAR_IMAGE_BITS for prior in dphotos),
                f"Gate D near-duplicate or invalid fingerprint {uid}")
            if images is not None:
                require(photo(images / row["file_name"]) == (row["sha256"], fingerprint), f"COCO image changed: {uid}")
    require(queue["confirm_blocks"] == confirm_blocks(cohorts), "SDXL key block pairings changed")
    return cohorts
