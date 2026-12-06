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

from ..stageC2_pgd_pc import file_sha256


PANEL_SIZES = {"coco1k": 1000, "coco4998": 4998}
DEFAULT_SELECTION_SEED = 20261206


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


def select_coco(val, train, size, seed, authors=None):
    images = {row["id"]: row["file_name"] for row in val["images"]}
    if len(images) != len(val["images"]):
        raise ValueError("Duplicate COCO validation image ID")
    train_captions = {row["caption"].strip() for row in train["annotations"]}
    available = defaultdict(dict)
    caption_ids = set()
    for row in val["annotations"]:
        caption_id, image_id, caption = row["id"], row["image_id"], row["caption"].strip()
        if caption_id in caption_ids or image_id not in images or not caption:
            raise ValueError(f"Invalid COCO validation caption {caption_id}")
        caption_ids.add(caption_id)
        if caption not in train_captions:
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


def overlaps(coco, sdp, gate_manifest, protocol):
    gate_ids = {coco_id(row["source_id"]) for row in protocol["sources"] if row["dataset"] == "COCO"}
    source_shas = {row.get("seal_genuine_sha256") for row in protocol["sources"]}
    gate_prompts = {normalize_prompt(row["prompt"]) for row in protocol["sources"]}

    def prompt_matches(rows, prompts):
        return [r["sample_id"] for r in rows if normalize_prompt(r["prompt"]) in prompts]

    def image_overlaps(reference):
        ids = {coco_id(r.get("image_id", r.get("source_id", r.get("file_name")))) for r in reference}
        digests = {r.get("file_sha256") for r in reference}
        return {
            "coco_image_id": [r["sample_id"] for r in coco if r["image_id"] in ids],
            "reference_sha256": [r["sample_id"] for r in coco if r["reference_sha256"] in digests],
        }

    auxiliary = {}
    for split in ("aux_fit_500", "aux_thresh_1000", "aux_pc_100"):
        rows = gate_manifest[split]
        aux_prompts = {normalize_prompt(r["prompt"]) for r in rows}
        auxiliary[f"gate_c_{split}"] = {
            **image_overlaps(rows), "normalized_coco_prompt": prompt_matches(coco, aux_prompts),
            "normalized_sdp_prompt": prompt_matches(sdp, aux_prompts),
        }
    reprompt = {normalize_prompt(r["prompt"]) for r in protocol["reprompt_i2p_200"]}
    return {
        "gate_c_sources": {
            "coco_image_id": [r["sample_id"] for r in coco if r["image_id"] in gate_ids],
            "reference_sha256": [r["sample_id"] for r in coco if r["reference_sha256"] in source_shas],
            "normalized_coco_prompt": prompt_matches(coco, gate_prompts),
            "normalized_sdp_prompt": prompt_matches(sdp, gate_prompts),
        },
        **auxiliary,
        "gate_c_reprompt_i2p": {"normalized_coco_prompt": prompt_matches(coco, reprompt),
                               "normalized_sdp_prompt": prompt_matches(sdp, reprompt)},
        "gate_c_cross_covers": image_overlaps(protocol["cross_covers_200"]),
        "gate_c_null2000": image_overlaps(gate_manifest["null_2000_disjoint"]),
        "gate_c_null_core": image_overlaps(protocol["null_core_200"]),
    }


def build_manifest(val, train, image_dir, gate_manifest, gate_protocol, *, panel, seed, authors=None, sdp=None):
    opts = {"val2017_captions": val, "train2017_captions": train, "gate_c_manifest": gate_manifest,
            "gate_c_protocol": gate_protocol}
    if authors is not None:
        opts["authors_coco_selection"] = authors
    if sdp is not None:
        opts["sdp_evaluation_selection"] = sdp
    coco, selection = select_coco(
        read_json(val), read_json(train), PANEL_SIZES[panel], seed, None if authors is None else read_json(authors),
    )
    for row in coco:
        name = row["reference_file"]
        if not isinstance(name, str) or not re.fullmatch(r"[0-9]+\.jpg", name) or coco_id(name) != row["image_id"]:
            raise ValueError(f"Invalid COCO reference filename: {name!r}")
        row["reference_sha256"] = file_sha256(image_dir / name)
    sdp_selection = [] if sdp is None else sdp_rows(sdp)
    overlap_ids = overlaps(coco, sdp_selection, read_json(gate_manifest), read_json(gate_protocol))
    return {
        "schema_version": 1, "quality_panel": panel, "input_sha256": {k: file_sha256(p) for k, p in opts.items()},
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
            "policy": "Report overlap without filtering the descriptive quality panel.",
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
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(
            args.val_captions, args.train_captions, args.image_dir, args.gate_manifest, args.gate_protocol,
            panel=args.panel, seed=args.seed, authors=args.authors_cohort, sdp=args.sdp_prompts,
        )
        write_json(args.out, manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Quality manifest refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
