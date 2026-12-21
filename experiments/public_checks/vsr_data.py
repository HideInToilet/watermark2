"""Use the public VSR random test split on its annotated COCO 2017 photos."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

from pope_data import download, sha, ALIASES

REVISION = "b27a0af0ee1462d2b6b92c8c83e869d9254a241a"
URL = (f"https://raw.githubusercontent.com/cambridgeltl/visual-spatial-reasoning/{REVISION}"
       "/data/splits/random/test.jsonl")
DIGEST = "8ade82a0b93ac9dc1e53f6cf1f11e9d5536776a3715102b6b4d27d4f81d551cc"
DIRECT = ("left of", "right of", "above", "below")
SIDE = {"at the left side of": "left of", "at the right side of": "right of"}


def read(home):
    path = home / "test.jsonl"
    if sha(path) != DIGEST:
        raise ValueError("Changed VSR test split")
    raw = [json.loads(s) for s in path.read_bytes().splitlines()]
    if len(raw) != 2195:
        raise ValueError("Bad split size")
    subset = []
    images = {}
    for idx, r in enumerate(raw, 1):
        rel = r["relation"]
        if rel not in DIRECT and rel not in SIDE:
            continue
        name = r["image"]
        url = re.fullmatch(r"http://images\.cocodataset\.org/(train2017|val2017)/([0-9]{12}\.jpg)",
                           r["image_link"])
        if not url or name != url[2]:
            raise ValueError("Unexpected photo name")
        link = f"https://s3.amazonaws.com/images.cocodataset.org/{url[1]}/{name}"
        if images.setdefault(name, link) != link:
            raise ValueError("Inconsistent image")
        m = re.fullmatch(r"The (.+) is "+rel+r" the (.+)\.", r["caption"])
        if m is None or r["label"] not in (0, 1):
            raise ValueError("Unexpected caption")
        a, b = [ALIASES.get(x, x) for x in m.groups()]
        subset.append(("direct" if rel in DIRECT else "side", idx, name, a, b,
                       SIDE.get(rel, rel), bool(r["label"])))
    if len(images) != 363 or Counter(x[0] for x in subset) != dict(direct=198, side=176):
        raise ValueError("Unexpected subset")
    return subset, images


def prepare(home):
    home.mkdir(parents=True, exist_ok=True)
    download((URL, home/"test.jsonl", DIGEST))
    _, bank = read(home)
    (home/"images").mkdir(exist_ok=True)
    jobs = [(bank[n], home/"images"/n, None) for n in sorted(bank)]
    hashes = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        for i, h in enumerate(executor.map(download, jobs), 1):
            hashes.append(h)
            if i % 50 == 0:
                print("VSR", i, flush=True)
    if len(set(hashes)) != len(bank):
        raise ValueError("Duplicate photos")
    print("complete", hashlib.sha256("".join(hashes).encode()).hexdigest())


if __name__ == "__main__":
    if os.getenv("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Use the remote research host")
    prepare(Path(os.environ["ROOT"])/"inputs/vsr")
