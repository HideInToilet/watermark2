"""Deterministic COCO split selection for Gate D."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from PIL import Image


SPLITS = {"dev8": 8, "cal64": 64, "aux_pc_100": 100, "confirm128": 128,
          "dev8_covers": 8, "confirm128_covers": 128}
NEAR_IMAGE_BITS = 4
SEED = "gateD-coco-val2017-20261208"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def bigrams(text):
    words = re.findall(r"\w+", text)
    return set(zip(words, words[1:]))


class CaptionIndex:
    def __init__(self, captions=()):
        self.exact = set()
        self.by_pair = defaultdict(set)
        for caption in captions:
            self.add(caption)

    def add(self, text):
        if text not in self.exact:
            self.exact.add(text)
            for pair in bigrams(text):
                self.by_pair[pair].add(text)

    def conflicts(self, text):
        if not text or text in self.exact:
            return True
        pairs = bigrams(text)
        candidates = set().union(*(self.by_pair[p] for p in pairs))
        for other in candidates:
            other_pairs = bigrams(other)
            if 5 * len(pairs & other_pairs) >= 4 * len(pairs | other_pairs):
                return True
        return False


def photo_fingerprint(path):
    with Image.open(path) as image:
        image.draft("L", (72, 64))
        pixels = tuple(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    return sum((pixels[i] > pixels[i + 1]) << (i - i // 9) for i in range(71) if i % 9 != 8)


def exclusions(manifest, protocol):
    sources = protocol["sources"]
    aux = [manifest[name] for name in ("aux_fit_500", "aux_thresh_1000", "aux_pc_100", "null_2000_disjoint")]
    refs = [protocol[name] for name in ("cross_covers_200", "null_core_200")]
    text_rows = [*sources, *protocol["reprompt_i2p_200"], *(r for rows in aux for r in rows)]
    texts = {normalize(row[k]) for row in text_rows for k in ("prompt", "seal_regen_target_prompt")
             if isinstance(row.get(k), str)}
    ids = set()
    sha = set()
    for row in [*(s for s in sources if s["dataset"] == "COCO"), *(r for rows in aux + refs for r in rows)]:
        for key in ("image_id", "source_id", "file_name", "path"):
            match = re.search(r"(?:^|[^0-9])([0-9]+)(?:\.(?:jpg|jpeg|png))?$", str(row.get(key)), re.I)
            if match:
                ids.add(int(match[1]))
        if "file_sha256" in row:
            sha.add(row["file_sha256"])
    sha.update(r["seal_genuine_sha256"] for r in sources if r.get("seal_genuine_sha256"))
    return ids, texts, sha


def build(val, train, image_dir, gate_c, protocol, *, splits=SPLITS):
    excluded_ids, excluded_text, excluded_sha = exclusions(gate_c, protocol)
    images = {row["id"]: row["file_name"] for row in val["images"]}
    if len(images) != len(val["images"]) or any(not re.fullmatch(r"[0-9]+\.jpg", f) for f in images.values()):
        raise ValueError("Invalid COCO validation image IDs or filenames")
    train_text = {normalize(row["caption"]) for row in train["annotations"]}
    candidates = defaultdict(list)
    for row in val["annotations"]:
        i = row["image_id"]
        if i in images and i not in excluded_ids and normalize(row["caption"]) not in train_text:
            candidates[i].append(row)
    near_text = CaptionIndex(excluded_text)
    hashes = set(excluded_sha)
    fingerprints = {photo_fingerprint(image_dir / images[i]) for i in excluded_ids & images.keys()
                    if (image_dir / images[i]).is_file()}
    initial_visual_count = len(fingerprints)
    eligible = (i for i in sorted(candidates, key=lambda x: hashlib.sha256(f"{SEED}:{x}".encode()).digest()))
    cohorts = {}
    for name, count in splits.items():
        rows = []
        for i in eligible:
            options = sorted(candidates[i], key=lambda row: row["id"])
            caption = next((row for row in options if not near_text.conflicts(normalize(row["caption"]))), None)
            path = image_dir / images[i]
            if caption is None or not path.is_file():
                continue
            png_sha = digest(path)
            fp = photo_fingerprint(path)
            if png_sha in hashes or any((fp ^ x).bit_count() <= NEAR_IMAGE_BITS for x in fingerprints):
                continue
            rows.append({"uid": i, "dataset": "COCO", "caption_id": caption["id"],
                         "prompt": caption["caption"].strip(), "file_name": images[i], "sha256": png_sha,
                         "dhash64": f"{fp:016x}"})
            hashes.add(png_sha)
            fingerprints.add(fp)
            near_text.add(normalize(caption["caption"]))
            if len(rows) == count:
                break
        if len(rows) != count:
            raise ValueError(f"Insufficient eligible COCO data for {name}: {len(rows)}/{count}")
        cohorts[name] = rows
    verify_disjoint(cohorts, excluded_ids, excluded_text, excluded_sha)
    return {"schema_version": 1, "seed": SEED, "cohorts": cohorts,
            "near_duplicate_rule": {"caption_bigram_jaccard_gte": 0.8, "image_dhash_hamming_lte": NEAR_IMAGE_BITS},
            "gate_c_visual_reference_fingerprints": initial_visual_count,
            "confirm_blocks": [{"block_id": i, "uids": [r["uid"] for r in cohorts["confirm128"][i*16:(i+1)*16]]}
                               for i in range(8)] if "confirm128" in cohorts else []}


def verify_disjoint(cohorts, ids=(), texts=(), hashes=()):
    seen_id, seen_sha = set(ids), set(hashes)
    seen_text = CaptionIndex(texts)
    seen_visual = set()
    for rows in cohorts.values():
        for row in rows:
            uid, sha, fp = row["uid"], row["sha256"], int(row["dhash64"], 16)
            caption = normalize(row["prompt"])
            if (type(uid) is not int or uid < 0 or uid in seen_id or sha in seen_sha
                    or seen_text.conflicts(caption) or any((fp ^ x).bit_count() <= NEAR_IMAGE_BITS for x in seen_visual)):
                raise ValueError(f"Overlapping or invalid Gate D identity {uid!r}")
            seen_id.add(uid)
            seen_sha.add(sha)
            seen_visual.add(fp)
            seen_text.add(caption)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("val", "train", "images", "gate-c", "protocol", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    paths = {k: getattr(args, k) for k in ("val", "train", "gate_c", "protocol")}
    data = {k: json.loads(p.read_bytes()) for k, p in paths.items()}
    report = build(data["val"], data["train"], args.images, data["gate_c"], data["protocol"])
    report["inputs_sha256"] = {k: digest(p) for k, p in paths.items()}
    raw = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(hashlib.sha256(raw).hexdigest(), {k: len(v) for k, v in report["cohorts"].items()})


if __name__ == "__main__":
    main()
