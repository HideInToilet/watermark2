"""Immutable checkpoint records and exclusive SDXL run custody."""

from contextlib import contextmanager
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from ..gateC_confirm_20261203.stageC2_pgd_pc import config_sha256, file_sha256
from .protocol import KEY_NAMES, read, require


def publish(path, content):
    """Atomically publish a file with create-only semantics and owner-only mode."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_json(path, value):
    publish(path, (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())
    return file_sha256(path)


@contextmanager
def writer_lock(root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = root / ".writer.lock"
    require(not path.is_symlink(), "Linked writer lock")
    with path.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def entropy_file(root, smoke):
    names = ("smoke2",) if smoke else tuple(name for name in KEY_NAMES if name != "smoke2")
    path = root / ".private_key_entropy"
    if not path.exists():
        require(not (root / "run.json").exists() and not (root / "jobs").exists(), "Original SDXL key material is missing")
        publish(path, os.urandom(32 * len(names)))
    require(not path.is_symlink() and path.stat().st_mode & 0o077 == 0 and path.stat().st_uid == os.getuid(),
            "Unsafe permissions on SDXL private key material")
    raw = path.read_bytes()
    require(len(raw) == 32 * len(names), "Incorrect SDXL key material size")
    entropy = {name: raw[pos * 32:(pos + 1) * 32] for pos, name in enumerate(names)}
    require(len(set(entropy.values())) == len(names), "SDXL keys are not independent")
    digests = {name: sha256(b"gateE-key-entropy-v1|" + name.encode() + b"|" + secret).hexdigest()
               for name, secret in entropy.items()}
    return entropy, digests


def png_bytes(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


class Checkpoints:
    def __init__(self, root, run_sha):
        self.root = root
        self.run_sha = run_sha

    def path(self, name, suffix=".json"):
        path = self.root / "jobs" / f"{name}{suffix}"
        require(path.resolve() == path.absolute(), f"Linked checkpoint path {path}")
        return path

    def load(self, name, identity):
        path = self.path(name)
        if not path.is_file():
            return None
        doc = read(path)
        require(doc["run_sha256"] == self.run_sha and doc["identity"] == identity
                and config_sha256(doc["data"]) == doc["data_sha256"], f"Corrupt or foreign checkpoint {name}")
        return doc["data"]

    def save(self, name, identity, data):
        return publish_json(self.path(name), {"run_sha256": self.run_sha, "identity": identity,
                            "data": data, "data_sha256": config_sha256(data)})

    def record(self, name, identity, compute, *, allow_compute):
        result = self.load(name, identity)
        if result is None:
            require(allow_compute, f"Incomplete checkpoint {name}")
            result = compute()
            self.save(name, identity, result)
        return result

    def images(self, name, identity, produce, *, allow_compute):
        from .runtime import SIZE

        image_path = self.path(name, ".png")
        existing = self.load(name, identity)
        if existing is None:
            require(allow_compute, f"Incomplete image checkpoint {name}")
            image, stats = produce()
            require(image.mode == "RGB" and image.size == SIZE, "Invalid SDXL release geometry")
            raw = png_bytes(image)
            digest = sha256(raw).hexdigest()
            if image_path.exists():
                require(file_sha256(image_path) == digest, f"Unpaired image checkpoint {name}")
            else:
                publish(image_path, raw)
            existing = {"sha256": digest, "metrics": stats}
            self.save(name, identity, existing)
        require(file_sha256(image_path) == existing["sha256"], f"Changed SDXL release {name}")
        with Image.open(image_path) as image:
            require(image.size == SIZE and image.mode == "RGB" and image.format == "PNG", "Invalid release checkpoint")
            return image.copy(), existing["sha256"]
