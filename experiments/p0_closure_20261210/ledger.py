"""Resumable P0 evidence with immutable rows and atomic progress markers."""

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile
from time import time

import numpy as np

from experiments.gateE_sdxl_dct128.checkpoints import publish

from .assets import BUDGET_BYTES, disk_receipt
from .protocol import PROTOCOL_SHA, canonical, digest, require

MAX_ROW_BYTES = 512 * 1024
MAX_BLOB_BYTES = 128 * 1024
MAX_CACHE_BYTES = 256 * 2**20


def replace(path, document):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(canonical(document))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


def read(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    canonical(value)
    return value


def valid_name(name):
    require(name and all(c.isalnum() or c in "._-" for c in name) and name not in (".", ".."), "Invalid row name")
    return name


class Ledger:
    def __init__(self, root, config, jobs, *, max_blobs):
        self.root = root
        self.jobs = frozenset(valid_name(name) for name in jobs)
        require(len(self.jobs) == len(jobs) and jobs, "Expected unique nonempty job queue")
        self.track = config["track"]
        contour = {"protocol_sha256": PROTOCOL_SHA, "config": config, "jobs": sorted(self.jobs),
                   "planned_max_rows_bytes": len(self.jobs) * MAX_ROW_BYTES,
                   "planned_max_blob_bytes": max_blobs * MAX_BLOB_BYTES}
        self.run_sha = digest(contour)
        record = {"run": contour, "run_sha256": self.run_sha}
        path = root / "run.json"
        if not path.exists():
            publish(path, canonical(record))
        require(read(path) == record, "Run configuration, inputs or code changed since checkpoint creation")
        require(self.projected_bytes < BUDGET_BYTES, "Projected run storage exceeds budget")
        self.completed = set()
        for path in (self.root / "rows").glob("*.json"):
            self._row(path.stem)
            self.completed.add(path.stem)

    @property
    def projected_bytes(self):
        return read(self.root / "run.json")["run"]["planned_max_rows_bytes"] + read(
            self.root / "run.json")["run"]["planned_max_blob_bytes"] + MAX_CACHE_BYTES

    def _row(self, name):
        require(name in self.jobs, f"Unexpected checkpoint {name}")
        path = self.root / "rows" / (name + ".json")
        if not path.exists():
            return None
        row = read(path)
        require(row["run_sha256"] == self.run_sha and row["job"] == name
                and row["status"] == "complete" and row["payload_sha256"] == digest(row["payload"]),
                f"Untrusted checkpoint {name}")
        return row["payload"]

    def run(self, name, evaluate):
        row = self._row(name)
        if row is not None:
            return row
        started = time()
        payload = evaluate()
        require(isinstance(payload, dict) and payload, f"Empty payload from {name}")
        body = canonical({"run_sha256": self.run_sha, "job": name, "status": "complete",
                          "payload": payload, "payload_sha256": digest(payload), "seconds": time() - started})
        require(len(body) <= MAX_ROW_BYTES, f"Checkpoint {name} exceeds reserved space")
        publish(self.root / "rows" / (name + ".json"), body)
        self.completed.add(name)
        if len(self.completed) % 10 == 0:
            disk_receipt()
        self.progress("running", last=name)
        print(f"{name}: {len(self.completed)}/{len(self.jobs)} complete", flush=True)
        return payload

    def progress(self, state, **extras):
        replace(self.root / "progress.json", {"status": state, "run_sha256": self.run_sha,
                                             "completed": len(self.completed), "expected": len(self.jobs),
                                             "pid": os.getpid(), "unix_time": time(), **extras})

    def complete(self, summary):
        require(self.completed == self.jobs, f"Incomplete queue ({len(self.completed)}/{len(self.jobs)})")
        path = self.root / "summary.json"
        replace(path, {"run_sha256": self.run_sha, "n_jobs": len(self.jobs), **summary})
        self.progress("complete")
        success = self.root / f"TRACK_{self.track}_DONE"
        replace(success, read(self.root / "progress.json"))
        (self.root / f"TRACK_{self.track}_FAILED").unlink(missing_ok=True)

    def fail(self, exc):
        self.progress("failed", reason=f"{type(exc).__name__}: {exc}")
        replace(self.root / f"TRACK_{self.track}_FAILED", read(self.root / "progress.json"))

    def freeze(self, name, payload=None):
        path = self.root / "state" / (valid_name(name) + ".json")
        if not path.exists():
            require(payload is not None, f"Missing frozen run state {name}")
            publish(path, canonical({"run_sha256": self.run_sha, "payload": payload,
                                     "payload_sha256": digest(payload)}))
        document = read(path)
        require(document["run_sha256"] == self.run_sha and document["payload_sha256"] == digest(document["payload"]),
                f"Untrusted frozen run state {name}")
        if payload is not None:
            require(digest(payload) == document["payload_sha256"], f"Frozen run state changed for {name}")
        return document["payload"]

    def seeds(self, name, count):
        valid_name(name)
        path = self.root / "pc_seeds" / (name + ".json")
        if not path.exists():
            seeds = []
            while len(seeds) < count:
                value = secrets.randbits(63)
                if value not in seeds:
                    seeds.append(value)
            publish(path, canonical({"run_sha256": self.run_sha, "seeds": seeds}))
        document = read(path)
        seeds = document["seeds"]
        require(document["run_sha256"] == self.run_sha and len(seeds) == len(set(seeds)) == count
                and all(type(v) is int and 0 <= v < 2**63 for v in seeds), "Invalid purifier seed provenance")
        return seeds

    def latent(self, name, evaluate=None):
        valid_name(name)
        path = self.root / "latents" / (name + ".npz")
        if not path.exists():
            require(evaluate is not None, f"Required scored A1 latent is missing: {name}")
            z = np.asarray(evaluate(), dtype=np.float32)
            require(z.shape == (4, 64, 64) and np.isfinite(z).all(), "Invalid saved latent")
            stream = io.BytesIO()
            np.savez(stream, z=z, run_sha256=self.run_sha, latent_name=name,
                     latent_sha256=digest_latent(z))
            data = stream.getvalue()
            require(len(data) <= MAX_BLOB_BYTES, "Saved latent exceeds reservation")
            publish(path, data)
        with np.load(path, allow_pickle=False) as document:
            require(document["run_sha256"].item() == self.run_sha and document["latent_name"].item() == name,
                    "Saved latent has wrong provenance")
            z = document["z"]
            require(document["latent_sha256"].item() == digest_latent(z), "Saved latent digest mismatch")
        require(z.shape == (4, 64, 64) and z.dtype == np.float32 and np.isfinite(z).all(), "Invalid saved latent")
        return z


def digest_latent(z):
    from hashlib import sha256
    return sha256(np.ascontiguousarray(z).tobytes()).hexdigest()


@contextmanager
def exclusive(root, *, blocking=False):
    import fcntl

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(root.is_dir() and not root.is_symlink(), "Unexpected run root")
    path = root / ".writer.lock"
    require(not path.is_symlink(), "Linked writer lock")
    with path.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def entropy(root):
    path = root / ".private_entropy"
    if not path.exists():
        require(not (root / "run.json").exists(), "Cannot resume without the original private entropy")
        publish(path, secrets.token_bytes(32))
    require(path.is_file() and not path.is_symlink(), "Unsafe private entropy path")
    if os.name == "posix":
        require(path.stat().st_mode & 0o077 == 0 and path.stat().st_uid == os.getuid(),
                "Unsafe private entropy permissions")
    secret = path.read_bytes()
    require(len(secret) == 32, "Invalid private entropy")
    return secret
