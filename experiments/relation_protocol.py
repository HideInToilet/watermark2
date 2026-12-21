"""Frozen inputs, transport controls and public configuration for the GenEval study."""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from claimbind import carrier as transport
from claimbind import relation32 as code
from claimbind import relation_verify as verify
from claimbind import schema, verifier, verifier_v5
from experiments import run_claimbind_sd21 as sd
from experiments import run_claimbind_v5 as v5

SOURCE = "https://github.com/djghosh13/geneval/blob/af4902f24d3ca90ebbb446dd9891a59e0f82725f/prompts/evaluation_metadata.jsonl"
SHA = "5c48e0813e812e3c373fa5c8ed07a8f0a483be30272b4427b0559c8048e67c13"
PREFIX = "watermark2/geneval/intent/1/"
N = 553
BATCH = 4
RHO = 0.4618
ORDINARY = ("Clean", "JPEG90", "JPEG25", "Blur3", "Resize0.75")
TASKS = (*ORDINARY, "RepromptSD21", "Natural", "Unsigned")
# Paths are supplied only on the experiment host.
ROOT = Path(os.getenv("RELATION_WORK", "relation-work"))
CACHE = ROOT / "private"
PUBLIC = ROOT / "public"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hash_label(label):
    return hashlib.sha256((PREFIX+label).encode()).digest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


def groups():
    return [list(range(i, min(N, i+BATCH))) for i in range(0, N, BATCH)]


@lru_cache(None)
def cases():
    src = Path(os.environ["GENEVAL_INPUT"])
    if sha(src) != SHA:
        raise ValueError("Changed GenEval inputs")
    rows = [json.loads(x) for x in src.read_bytes().splitlines()]
    if len(rows) != N or len({r["prompt"] for r in rows}) != N:
        raise ValueError("Unexpected panel")
    ids = []
    for row in rows:
        s = code.from_metadata(row)
        if code.unpack(code.pack(s)) != s:
            raise ValueError("Changed declaration")
        ids.append(code.rank(s))
    if len(set(ids)) != 552 or ids[356] != ids[443]:
        raise ValueError("Changed graph multiplicity")
    if any(ids[i] == ids[target(i)] for i in range(N)):
        raise ValueError("Repeated task graph")
    return rows


@lru_cache(None)
def photos():
    folder = Path(os.environ["RELATION_PHOTOS"])
    pool = sorted(folder.glob("*.jpg"), key=lambda f: hash_label("photo/"+f.name))
    if len(pool) < N:
        raise ValueError("Incomplete natural control bank")
    return pool[:N]


def target(i):
    return (i+N//2) % N


def keygroup(i):
    return i // 20


@lru_cache(None)
def issuer(group):
    # Deterministic experimental keys. This is a separate format-specific namespace.
    return transport.HybridClaimCarrier(hash_label(f"issuer/{group}"),
        transport.HybridClaimConfig(
            r_core_freeze=18., r_slot_max=64.,
            band_edges=((18., 28.), (28., 44.), (44., 64.)),
            gamma_l32_bands=(.38, .58, .64), gamma_global_bands=(.32, .46, .52),
            slot_reps=120, global_coords=5760))


def draft(i):
    seed = int.from_bytes(hash_label(f"draft/{i}")[:8], "big")
    return issuer(keygroup(i)).prepare_draft_latent(seed=seed)


def prompt(i):
    return cases()[i]["prompt"]


def intent(i):
    return code.from_metadata(cases()[i])


def unmarked(i):
    seed = int.from_bytes(hash_label(f"unsigned/{i}")[:8], "big")
    return np.random.default_rng(seed).standard_normal((4, 64, 64)).astype(np.float32)


def plan(runner):
    raw = cases()
    records = [(i, row["tag"], code.rank(intent(i)), target(i), keygroup(i)) for i, row in enumerate(raw)]
    paths = [sha(f) for f in photos()]
    if len(set(paths)) != N:
        raise ValueError("Unexpected duplicate control")
    # No resampling. Record possible collisions within each key group.
    pair = [(keygroup(i), draft(i)["nonce_u16"]) for i in range(N)]
    return dict(input=SHA, url=SOURCE, prefix=PREFIX, n=N, distinct=552, rows=fingerprint(records),
                photos=fingerprint(paths), batch=BATCH, groups=keygroup(N-1)+1,
                repeats_in_key=len(pair)-len(set(pair)), rho=RHO, tasks=list(TASKS)+["WrongKey"],
                issuance="one draft and one release, global vector from draft; positive objects from structured metadata",
                primary="exact 32-bit recovery among all clean images, plus full verification among all clean images",
                secondary="retention on five normal queries, acceptance under Reprompt, three negative controls",
                steps=50, guidance=7.5, version=1,
                scripts={Path(p).name:sha(p) for p in [runner, __file__, transport.__file__,
                         schema.__file__, code.__file__, verify.__file__, verifier.__file__,
                         verifier_v5.__file__, sd.__file__, v5.__file__]})


def lock(runner, create=False):
    path = PUBLIC / "protocol.json"
    if create:
        CACHE.mkdir(exist_ok=True, parents=True)
        PUBLIC.mkdir(exist_ok=True, parents=True)
    p = plan(runner)
    if create and not path.exists():
        save(path, p)
    if json.loads(path.read_bytes()) != p:
        raise ValueError("Protocol drift")
    return fingerprint(p)
