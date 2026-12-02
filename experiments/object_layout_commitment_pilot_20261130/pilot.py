import argparse
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

ROOT = Path("/data0/liyanlei/watermark_research")
RUN = Path(__file__).resolve().parent
SOURCE = ROOT / "runs/commit_steer_stage6_20261126/coco1k_fid"
SSCD = ROOT / "models/sscd/sscd_disc_mixup.torchscript.pt"
DETECTOR = RUN / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
AUTH_BITS = 192
AUTH_THRESHOLD = 136 / AUTH_BITS
MIN_OBJECTS = 2
MAX_OBJECTS = 3
DET_SCORE = 0.40
GROUPS = {"layout": 16, "rgb": 16, "object": 32}
METHODS = {
    "global64": {"global": 64},
    "layout64": {"layout": 64},
    "rgb64": {"rgb": 64},
    "object64": {"object": 64},
    "graph64": GROUPS,
}
BENIGN = ("same_noise_guided", "jpeg25", "blur4", "brightness1.4", "center_crop0.8")
NEGATIVE = ("same_prompt_other_noise", "different_prompt")


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_key():
    path = RUN / "private_projection_key.bin"
    try:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
            handle.write(os.urandom(32))
    except FileExistsError:
        pass
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError("Invalid pilot key")
    return key


def seeded_rng(key, label):
    digest_bytes = hmac.digest(key, label.encode(), "sha256")
    return np.random.default_rng(int.from_bytes(digest_bytes, "big"))


def image_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


class ObjectFeatures:
    def __init__(self, device):
        self.device = torch.device(device)
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.names = weights.meta["categories"]
        self.detector = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
        state = torch.load(DETECTOR, map_location="cpu", weights_only=True)
        self.detector.load_state_dict(state)
        self.detector.to(self.device).eval()
        self.sscd = torch.jit.load(str(SSCD), map_location=self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def describe(self, image):
        return self.describe_batch([image])[0]

    @torch.inference_mode()
    def describe_batch(self, images):
        images = [im.convert("RGB") for im in images]
        tensors = [image_tensor(im).to(self.device) for im in images]
        predictions = self.detector(tensors)
        batches = []
        image_patches = []
        for im, prediction in zip(images, predictions):
            width, height = im.size
            boxes = prediction["boxes"].cpu().numpy()
            labels = prediction["labels"].cpu().numpy()
            scores = prediction["scores"].cpu().numpy()
            found = []
            for box, label, score in zip(boxes, labels, scores):
                if score < DET_SCORE:
                    break
                x1, y1, x2, y2 = box
                if (x2 - x1) * (y2 - y1) < 0.01 * width * height:
                    continue
                found.append((int(label), box, float(score)))
                if len(found) == MAX_OBJECTS:
                    break
            # Canonical order uses category first and x position for repeated categories.
            found.sort(key=lambda detection: (detection[0], float(detection[1][0] + detection[1][2])))
            entry = []
            image_patches.append(im)
            for label, box, score in found:
                x1, y1, x2, y2 = box.astype(np.float64)
                dx, dy = 0.10 * (x2 - x1), 0.10 * (y2 - y1)
                crop = im.crop((round(x1 + dx), round(y1 + dy), round(x2 - dx), round(y2 - dy)))
                if min(crop.size) < 2:
                    continue
                center = [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height)]
                rgb = np.asarray(crop, dtype=np.float64).reshape(-1, 3) / 255
                entry.append((label, center, score, np.r_[1.0, rgb.mean(0) - 0.5, rgb.std(0)]))
                image_patches.append(crop)
            batches.append(entry)
        pixels = torch.stack([
            image_tensor(im.resize((288, 288), Image.Resampling.BICUBIC)) for im in image_patches
        ]).to(self.device)
        embeddings = self.sscd((pixels - self.mean) / self.std).float().cpu().numpy()
        result = []
        index = 0
        for objects in batches:
            global_embedding = embeddings[index]
            index += 1
            count = len(objects)
            features = {"global": unit(global_embedding)}
            attributes = [
                {"label": self.names[label], "center": center, "score": score}
                for label, center, score, _ in objects
            ]
            if count >= MIN_OBJECTS:
                layout = np.zeros((3, 2))
                colors = np.zeros((MAX_OBJECTS, 7))
                appearance = np.zeros((MAX_OBJECTS, len(self.names) + global_embedding.size))
                for slot, (label, _, _, rgb) in enumerate(objects):
                    colors[slot] = rgb
                    appearance[slot, label] = 1
                    appearance[slot, len(self.names):] = unit(embeddings[index + slot])
                for pair, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
                    if j < count:
                        distance = np.linalg.norm(np.subtract(objects[i][1], objects[j][1])) / math.sqrt(2)
                        layout[pair] = (1, 4 * (distance - 0.30))
                features.update(layout=layout.ravel(), rgb=colors.ravel(), object=appearance.ravel())
            index += count
            result.append((features, attributes))
        return result


class Payloads:
    def __init__(self, key):
        self.key = key
        self.projections = {}

    def project(self, features, method):
        groups = METHODS[method]
        if any(group not in features for group in groups):
            return None
        projections = []
        for group, bits in groups.items():
            vector = features[group]
            tag = (group, len(vector), bits)
            if tag not in self.projections:
                self.projections[tag] = seeded_rng(self.key, f"projection:{tag}").standard_normal((len(vector), bits))
            projections.append(vector @ self.projections[tag])
        return projections

    def encode(self, features, method):
        projected = self.project(features, method)
        if projected is None:
            return None
        return (np.concatenate(projected) >= 0).astype(np.uint8)

    def score(self, features, recovered_bits, method):
        projected = self.project(features, method)
        if projected is None or recovered_bits is None:
            return None
        signed = 2 * np.asarray(recovered_bits, dtype=np.float64) - 1
        offset = 0
        weighted_distance = 0
        for group in projected:
            size = len(group)
            cosine = float(np.dot(signed[offset:offset + size], unit(group))) / math.sqrt(size)
            weighted_distance += size * (1 - cosine)
            offset += size
        return {
            "distance": weighted_distance / len(signed),
            "hamming": float(np.mean((np.concatenate(projected) >= 0) != recovered_bits)),
        }


def load_image(directory, idx):
    with Image.open(SOURCE / "images" / directory / f"{idx:04d}.png") as image:
        return image.convert("RGB")


def edited(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=25)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        jpeg = compressed.convert("RGB")
    width, height = image.size
    cropped = image.crop((width // 10, height // 10, width - width // 10, height - height // 10))
    return [
        jpeg, image.filter(ImageFilter.GaussianBlur(radius=4)),
        ImageEnhance.Brightness(image).enhance(1.4), cropped.resize(image.size, Image.Resampling.BICUBIC)
    ]


def cohort():
    source_protocol = json.loads((SOURCE / "protocol.json").read_bytes())
    prompts = sorted(
        source_protocol["prompts"],
        key=lambda row: hashlib.sha256(f"object-layout-pilot|{row['coco_image_id']}".encode()).digest(),
    )[:96]
    return {"calibration": prompts[:32], "confirmation": prompts[32:]}


def distances(rows, methods, conditions):
    return {
        method: [row["scores"][method][condition] for row in rows for condition in conditions]
        for method in methods
    }


def freeze_thresholds(calibration, methods, benign):
    scores = distances(calibration, methods, benign)
    n = len(calibration) * len(benign)
    valid = {m: sorted(s["distance"] for s in group if s is not None) for m, group in scores.items()}
    common_n = min(math.ceil(0.90 * n), *(len(group) for group in valid.values()))
    thresholds = {method: group[common_n - 1] if common_n else None for method, group in valid.items()}
    return {"target_90pct_n": math.ceil(0.90 * n), "common_calibration_n": common_n,
            "calibration_total": n, "valid_by_method": {m: len(g) for m, g in valid.items()},
            "thresholds": thresholds}


def summarize(rows, methods, conditions, calibration):
    out = {}
    for method in methods:
        threshold = calibration["thresholds"][method]
        out[method] = {}
        for condition in conditions:
            scores = [row["scores"][method][condition] for row in rows]
            valid = [score for score in scores if score is not None]
            values = [score["distance"] for score in valid]
            out[method][condition] = {
                "accepted": sum(value <= threshold for value in values) if threshold is not None else 0,
                "valid": len(valid), "total": len(scores),
                "median_distance": float(np.median(values)) if values else None,
                "mean_hamming": float(np.mean([s["hamming"] for s in valid])) if valid else None,
            }
    return out


def score_split(prompts, extractor, payloads, label):
    rows = []
    for i, row in enumerate(prompts):
        idx = row["idx"]
        other = prompts[(i + 1) % len(prompts)]["idx"]
        source = load_image("base_sscd", idx)
        images = [source, load_image("guid_sscd", idx), *edited(source),
                  load_image("base_hyb", idx), load_image("base_hyb", other)]
        descriptions = extractor.describe_batch(images)
        features, objects = descriptions[0]
        result = {"idx": idx, "other_idx": other, "objects": {"reference": objects}, "scores": {}}
        conditions = BENIGN + NEGATIVE
        for condition, (_, attributes) in zip(conditions, descriptions[1:]):
            result["objects"][condition] = attributes
        for method in METHODS:
            reference_bits = payloads.encode(features, method)
            result["scores"][method] = {
                condition: payloads.score(query, reference_bits, method)
                for condition, (query, _) in zip(conditions, descriptions[1:])
            }
        rows.append(result)
        if (i + 1) % 8 == 0:
            print(f"{label} {i + 1}/{len(prompts)}", flush=True)
    write_json(RUN / f"{label}_records.json", rows)
    return rows


def offline():
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    selection = cohort()
    protocol = {
        "source_protocol_sha256": digest(SOURCE / "protocol.json"),
        "detector_sha256": digest(DETECTOR),
        "sscd_sha256": digest(SSCD),
        "method_bits": METHODS,
        "min_objects": MIN_OBJECTS, "max_objects": MAX_OBJECTS, "detector_score": DET_SCORE,
        "benign": BENIGN, "negative": NEGATIVE, "cohorts": selection,
        "calibration": "90% absolute benign acceptance or the largest jointly achievable count",
    }
    write_json(RUN / "offline_protocol.json", protocol)
    payloads = Payloads(get_key())
    extractor = ObjectFeatures("cpu")
    rows = score_split(selection["calibration"], extractor, payloads, "calibration")
    threshold = freeze_thresholds(rows, METHODS, BENIGN)
    write_json(RUN / "offline_thresholds.json", threshold)
    rows = score_split(selection["confirmation"], extractor, payloads, "confirmation")
    write_json(RUN / "offline_summary.json", {
        "calibration": threshold,
        "confirmation": summarize(rows, METHODS, BENIGN + NEGATIVE, threshold),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["offline"])
    args = parser.parse_args()
    offline()
