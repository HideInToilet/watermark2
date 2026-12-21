"""Load the three published COCO POPE splits and the corresponding COCO images."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time

from PIL import Image

REVISION = "08d957b917e5a378a2f99d35b6293c536a66298b"
BASE = f"https://raw.githubusercontent.com/RUCAIBox/POPE/{REVISION}/output/coco/"
COCO = "https://s3.amazonaws.com/images.cocodataset.org/val2014/"
DIGEST = {
    "random": "ac25245170b975a5bdf9080b23fd431dfe6be458bc038259c1f4f09a6bef7994",
    "popular": "72c1a8ad45d0c13514f5f22598261df41d3b533854d29682e924db50ed8aa753",
    "adversarial": "420b3407db1fa9f1187a805dca41cb7b97fd91504e6c2179706188c107fb8ef8",
}
ALIASES = {"keyboard": "computer keyboard", "mouse": "computer mouse", "remote": "tv remote"}


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def read(home):
    all_rows = []
    seen = {}
    for split, digest in DIGEST.items():
        f = home / (split+".json")
        if sha(f) != digest:
            raise ValueError("Changed public probe")
        rows = [json.loads(line) for line in f.read_bytes().splitlines()]
        if len(rows) != 3000 or sum(r["label"] == "yes" for r in rows) != 1500:
            raise ValueError("Unexpected split")
        for idx, r in enumerate(rows, 1):
            name = r["image"]
            if not re.fullmatch(r"COCO_val2014_[0-9]{12}\.jpg", name):
                raise ValueError("Invalid image name")
            m = re.fullmatch(r"Is there an? (.+) in the image\?", r["text"])
            if m is None or r["question_id"] != idx or r["label"] not in ("yes", "no"):
                raise ValueError("Unexpected question")
            obj = ALIASES.get(m[1], m[1])
            label = r["label"] == "yes"
            if seen.setdefault((name, obj), label) != label:
                raise ValueError("Conflicting labels")
            all_rows.append((split, idx, name, obj, label))
    if len({k[0] for k in seen}) != 500 or len(seen) != 5127:
        raise ValueError("Unexpected union")
    return all_rows


def download(dest_info):
    import subprocess
    url, dest, expected = dest_info
    if not dest.exists():
        for attempt in range(5):
            try:
                raw = subprocess.check_output(["curl", "-fsSL", "--proto", "=https",
                                               "--connect-timeout", "8", "--max-time", "28", url])
                if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError("Unexpected digest")
                if expected is None:
                    from io import BytesIO
                    with Image.open(BytesIO(raw)) as im:
                        if im.format != "JPEG" or im.width > 4096 or im.height > 4096:
                            raise ValueError("Expected COCO JPEG")
                        im.load()
                tmp = dest.with_suffix(".partial")
                tmp.write_bytes(raw)
                tmp.replace(dest)
                break
            except (subprocess.CalledProcessError, OSError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    return sha(dest)


def prepare(home):
    home.mkdir(parents=True, exist_ok=True)
    for split, digest in DIGEST.items():
        download((BASE + f"coco_pope_{split}.json", home/(split+".json"), digest))
    raw = read(home)
    (home/"images").mkdir(exist_ok=True)
    jobs = [(COCO+n, home/"images"/n, None) for n in sorted({r[2] for r in raw})]
    bank = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, h in enumerate(executor.map(download, jobs), 1):
            bank.append(h)
            if i % 50 == 0:
                print("COCO", i, flush=True)
    if len(set(bank)) != 500:
        raise ValueError("Unexpected image duplicates")
    print("complete", hashlib.sha256("".join(bank).encode()).hexdigest())


if __name__ == "__main__":
    if os.getenv("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Use the remote research host")
    prepare(Path(os.environ["ROOT"])/"inputs/pope")
