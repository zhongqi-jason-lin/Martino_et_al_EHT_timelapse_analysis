"""SHA-256 of a file, used to tie a store to its base label volume."""
from __future__ import annotations
import hashlib


def source_sha256(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
