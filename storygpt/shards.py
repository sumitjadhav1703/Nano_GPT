"""Version 3 corpus files: rows of uint16 tokens, listed with their SHA-256 in manifest.json.

Free of torch, so the TPU machine, which trains with MaxText in JAX, can check them too."""

import hashlib

import numpy as np

CORPUS_V3 = "storygpt-corpus-v3"


def _check_file(folder, name, sha256):
    path = folder / name
    if not path.is_file():
        raise ValueError(f"Data file is missing: {name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"Data file does not match its SHA-256: {name}")
    return path


def verify_corpus(folder, manifest, vocab_size):
    """Check a version 3 corpus folder: tokenizer, training shards and validation files."""
    row = manifest["row"]
    _check_file(folder, "tokenizer.json", manifest["tokenizer"]["sha256"])
    if not manifest["shards"] or not manifest["validation"]:
        raise ValueError("The manifest lists no training shards or no validation files")
    for name, record in {**manifest["shards"], **manifest["validation"]}.items():
        path = _check_file(folder, name, record["sha256"])
        if path.stat().st_size != record["rows"] * row * 2:
            raise ValueError(f"Data file does not hold {record['rows']} rows: {name}")
        rows = np.memmap(path, dtype="<u2", mode="r").reshape(-1, row)
        for start in range(0, len(rows), 65536):
            if rows[start:start + 65536].max() >= vocab_size:
                raise ValueError(f"Data file has tokens outside the vocabulary: {name}")
