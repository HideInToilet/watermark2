"""Build deterministic, portable COCO quality manifests and optionally add SDP prompts."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import unicodedata

from ..stageC2_pgd_pc import config_sha256, file_sha256


PANEL_SIZES = {"coco1k": 1000, "coco4998": 4998}
DEFAULT_SELECTION_SEED = 20261206
COCO_VAL_IMAGES = 5000
MIN_COCO1K_ELIGIBLE = 2800
GATE_D_MANIFEST_SHA256 = "10778ba656f22eac4921be21348fbe561c59e60818dd8bee83df0b957981ec98"
ALLOWED_OVERLAP = "gate_c_null2000"


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, newline="\n") as stream:
            tmp = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def normalize_prompt(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def coco_id(value):
    match = re.search(r"(?:^|[^0-9])([0-9]+)(?:\.(?:jpg|jpeg|png))?$", str(value), flags=re.I)
    return int(match[1]) if match else None


def exact_captions(train):
    return {row["caption"].strip() for row in train["annotations"]}


def select_coco(val, train, size, seed, authors=None, *, excluded_ids=(), excluded_prompts=(), min_eligible=0):
    images = {row["id"]: row["file_name"] for row in val["images"]}
    if len(images) != len(val["images"]):
        raise ValueError("Duplicate COCO validation image ID")
    train_captions = exact_captions(train)
    available = defaultdict(dict)
    caption_ids = set()
    for row in val["annotations"]:
        caption_id, image_id, caption = row["id"], row["image_id"], row["caption"].strip()
        if caption_id in caption_ids or image_id not in images or not caption:
            raise ValueError(f"Invalid COCO validation caption {caption_id}")
        caption_ids.add(caption_id)
        if (image_id not in excluded_ids and caption not in train_captions
                and normalize_prompt(caption) not in excluded_prompts):
            available[image_id][caption_id] = caption
    if authors is None:
        pool = {image_id: min(choices) for image_id, choices in available.items()}
    else:
        pool = {row["image_id"]: row["caption_id"] for row in authors}
        if len(pool) != 4998 or len(authors) != len(pool):
            raise ValueError("Author selection must contain 4,998 distinct COCO image IDs")
        for image_id, caption_id in pool.items():
            if caption_id not in available.get(image_id, {}):
                raise ValueError(f"Author caption {caption_id} for image {image_id} is unavailable or occurs in training")
    order = sorted(pool, key=lambda image_id: hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest())
    if len(available) < min_eligible:
        raise ValueError(f"Need at least {min_eligible} eligible COCO images, found {len(available)}")
    if len(order) < size:
        raise ValueError(f"Need {size} eligible COCO references, found {len(order)}")
    chosen = [
        {"sample_id": f"coco:{image_id}", "image_id": image_id, "caption_id": pool[image_id],
         "prompt": available[image_id][pool[image_id]], "reference_file": images[image_id]}
        for image_id in order[:size]
    ]
    return chosen, {"validation_images": len(images), "eligible_images": len(available),
                    "eligible_but_unselected": len(available) - size, "selection_pool_images": len(pool)}


def sdp_rows(source):
    rows = read_json(source)
    if not isinstance(rows, list) or len(rows) != 1000:
        raise ValueError("SDP input must supply exactly 1,000 evaluation prompts with frozen IDs")
    selected = []
    for row in rows:
        source_id, prompt = row["id"], row["prompt"]
        if type(source_id) not in (str, int) or not str(source_id).strip() or not normalize_prompt(prompt):
            raise ValueError("Missing SDP evaluation ID or prompt")
        selected.append({"sample_id": f"sdp:{source_id}", "prompt": prompt})
    if len({r["sample_id"] for r in selected}) != 1000:
        raise ValueError("Duplicate SDP evaluation ID")
    return sorted(selected, key=lambda row: row["sample_id"])


def gate_groups(gate, protocol, gate_d):
    groups = {
        "gate_c_sources": protocol["sources"],
        **{f"gate_c_{split}": gate[split] for split in ("aux_fit_500", "aux_thresh_1000", "aux_pc_100")},
        "gate_c_reprompt_i2p": protocol["reprompt_i2p_200"],
        "gate_c_cross_covers": protocol["cross_covers_200"],
        ALLOWED_OVERLAP: gate["null_2000_disjoint"],
        "gate_c_null_core": protocol["null_core_200"],
    }
    if gate_d is not None:
        from ...gateD_dct128_20261208.manifest import SPLITS

        cohorts = gate_d["cohorts"]
        if {name: len(rows) for name, rows in cohorts.items()} != SPLITS:
            raise ValueError("Incomplete frozen Gate D exclusion cohorts")
        groups.update({f"gate_d_{split}": rows for split, rows in cohorts.items()})
    return groups


def gate_index(group, rows):
    id_fields = ("uid",) if group.startswith("gate_d_") else ("image_id", "source_id", "file_name", "path")
    if group == "gate_c_sources":
        image_rows = [r for r in rows if r["dataset"] == "COCO"]
    else:
        image_rows = rows
    return {
        "ids": {i for row in image_rows for field in id_fields if (i := coco_id(row.get(field))) is not None},
        "digests": {row[k] for row in rows for k in ("file_sha256", "seal_genuine_sha256", "sha256") if row.get(k)},
        "prompts": {normalize_prompt(row[k]) for row in rows for k in ("prompt", "seal_regen_target_prompt")
                    if isinstance(row.get(k), str)},
    }


def overlaps(coco, sdp, indexes, train):
    coco_prompts = {r["sample_id"]: normalize_prompt(r["prompt"]) for r in coco}
    sdp_prompts = {r["sample_id"]: normalize_prompt(r["prompt"]) for r in sdp}
    groups = {}
    for group, index in indexes.items():
        groups[group] = {
            "coco_image_id": [r["sample_id"] for r in coco if r["image_id"] in index["ids"]],
            "reference_sha256": [r["sample_id"] for r in coco if r["reference_sha256"] in index["digests"]],
            "normalized_coco_prompt": [i for i, prompt in coco_prompts.items() if prompt in index["prompts"]],
            "normalized_sdp_prompt": [i for i, prompt in sdp_prompts.items() if prompt in index["prompts"]],
        }
    null_hits = set().union(*groups[ALLOWED_OVERLAP].values())
    groups[ALLOWED_OVERLAP]["matched_samples"] = sorted(null_hits)
    train_captions = exact_captions(train)
    groups["train2017"] = {"exact_coco_caption": [r["sample_id"] for r in coco if r["prompt"] in train_captions]}
    return groups


def val_inventory(val, image_dir):
    """Freeze every val2017 JPEG for the FID reference distribution."""
    from PIL import Image

    val_images = {row["file_name"]: row["id"] for row in val["images"]}
    if any(len(group) != COCO_VAL_IMAGES for group in (val_images, set(val_images.values()), val["images"])):
        raise ValueError("Complete COCO val2017 requires 5,000 distinct images")
    actual = {p.name for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    if actual != val_images.keys():
        raise ValueError(f"COCO val2017 directory differs from captions ({len(val_images.keys() - actual)} missing, "
                         f"{len(actual - val_images.keys())} extra)")

    inventory = []
    for name, image_id in sorted(val_images.items()):
        if name != f"{image_id:012d}.jpg":
            raise ValueError(f"Invalid COCO reference filename: {name!r}")
        path = image_dir / name
        with Image.open(path) as image:
            if image.format != "JPEG":
                raise ValueError(f"Invalid COCO JPEG format: {name}")
            image.load()
        digest = file_sha256(path)
        inventory.append({"sample_id": f"coco:{image_id}", "reference_file": name, "reference_sha256": digest})
    return inventory


def build_manifest(val, train, image_dir, gate_manifest, gate_protocol, *, panel, seed, authors=None, sdp=None,
                   gate_d_manifest=None):
    opts = {"val2017_captions": val, "train2017_captions": train, "gate_c_manifest": gate_manifest,
            "gate_c_protocol": gate_protocol}
    if authors is not None:
        opts["authors_coco_selection"] = authors
    if sdp is not None:
        opts["sdp_evaluation_selection"] = sdp
    gate, protocol = read_json(gate_manifest), read_json(gate_protocol)
    val_data, train_data = read_json(val), read_json(train)
    extra, eligibility = {}, {}
    gate_d = None
    if gate_d_manifest is not None:
        if seed != DEFAULT_SELECTION_SEED or sdp is not None or authors is not None:
            raise ValueError("The disjoint COCO panel requires the frozen selection seed and project selection")
        opts["gate_d_manifest"] = gate_d_manifest
    input_shas = {k: file_sha256(p) for k, p in opts.items()}
    reference_shas = {}
    if gate_d_manifest is not None:
        if input_shas["gate_d_manifest"] != GATE_D_MANIFEST_SHA256:
            raise ValueError("Gate D manifest differs from the frozen digest")
        gate_d = read_json(gate_d_manifest)
        for label, pin in {"val2017_captions": "val", "train2017_captions": "train",
                           "gate_c_manifest": "gate_c", "gate_c_protocol": "protocol"}.items():
            if input_shas[label] != gate_d["inputs_sha256"][pin]:
                raise ValueError(f"{label} differs from the frozen Gate C/D exclusion inputs")
    indexes = {group: gate_index(group, rows) for group, rows in gate_groups(gate, protocol, gate_d).items()}
    if gate_d is not None:
        refs = val_inventory(val_data, image_dir)
        restricted = [index for group, index in indexes.items() if group != ALLOWED_OVERLAP]
        ids, prompts, digests = (set().union(*(index[k] for index in restricted)) for k in ("ids", "prompts", "digests"))
        ids.update(coco_id(r["reference_file"]) for r in refs if r["reference_sha256"] in digests)
        eligibility = {"excluded_ids": ids, "excluded_prompts": prompts,
                       "min_eligible": MIN_COCO1K_ELIGIBLE if panel == "coco1k" else 0}
        reference_shas = {r["reference_file"]: r["reference_sha256"] for r in refs}
        extra = {"fid_reference": {"split": "MS-COCO val2017", "n": len(refs), "rows": refs,
                                   "inventory_n": COCO_VAL_IMAGES, "inventory_sha256": config_sha256(refs)}}
    coco, selection = select_coco(val_data, train_data, PANEL_SIZES[panel], seed,
                                  None if authors is None else read_json(authors), **eligibility)
    for row in coco:
        name = row["reference_file"]
        if not isinstance(name, str) or not re.fullmatch(r"[0-9]+\.jpg", name) or coco_id(name) != row["image_id"]:
            raise ValueError(f"Invalid COCO reference filename: {name!r}")
        row["reference_sha256"] = reference_shas[name] if eligibility else file_sha256(image_dir / name)
    sdp_selection = [] if sdp is None else sdp_rows(sdp)
    overlap_ids = overlaps(coco, sdp_selection, indexes, train_data)
    if eligibility:
        for group, fields in overlap_ids.items():
            for field, hits in fields.items():
                if group != ALLOWED_OVERLAP and hits:
                    raise ValueError(f"Forbidden COCO overlap: {group}/{field} ({len(hits)} samples)")
    return {
        "schema_version": 1, "quality_panel": panel, "input_sha256": input_shas, **extra,
        "coco": {
            **selection, "n": len(coco), "reference_split": "MS-COCO val2017", "rows": coco,
            "selection": {
                "seed": seed, "order": "ascending SHA-256 of UTF-8 seed:image_id",
                "training_caption_exclusion": "stripped exact text compared to captions_train2017",
                "source": "author_supplied_ids" if authors is not None else "deterministic_project_selection",
                "caption": "author-supplied annotation ID" if authors is not None else
                "lowest eligible validation annotation ID per image",
            },
        },
        "sdp": {"status": "pending" if sdp is None else "ready", "n": len(sdp_selection),
                "reference_split": "Stable-Diffusion-Prompts evaluation", "rows": sdp_selection},
        "gate_c_overlap": {
            "policy": ("Exclude Gate C/D image IDs, exact image digests and normalized generation prompts, "
                       "except Gate C null_2000_disjoint. Exclude exact train2017 captions."
                       if eligibility else "Report overlap without filtering the descriptive quality panel."),
            "prompt_normalization": "Unicode NFKC, casefold and collapsed whitespace",
            "groups": {group: {field: {"n": len(ids), "sample_ids": ids} for field, ids in fields.items()}
                       for group, fields in overlap_ids.items()},
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("val-captions", "train-captions", "image-dir", "gate-manifest", "gate-protocol", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--panel", choices=tuple(PANEL_SIZES), required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SELECTION_SEED)
    parser.add_argument("--authors-cohort", type=Path, help="Author JSON list with image_id and caption_id")
    parser.add_argument("--sdp-prompts", type=Path, help="Frozen SDP evaluation JSON list with id and prompt")
    parser.add_argument("--gate-d-manifest", type=Path, help="Freeze disjoint prompts and the full val2017 FID inventory")
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(
            args.val_captions, args.train_captions, args.image_dir, args.gate_manifest, args.gate_protocol,
            panel=args.panel, seed=args.seed, authors=args.authors_cohort, sdp=args.sdp_prompts,
            gate_d_manifest=args.gate_d_manifest,
        )
        write_json(args.out, manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Quality manifest refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
