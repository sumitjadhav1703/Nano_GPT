"""Load the exact trusted lecture definitions without running its script."""

import ast
import hashlib
from pathlib import Path

EXPECTED = {
    "gpt.py": (
        "3fb0b9134f2d38c63ad1cc1f6a653809cef5932e6186b2f01bb13e65981e5c0f",
        ("Head", "MultiHeadAttention", "FeedFoward", "Block", "GPTLanguageModel"),
    ),
    "bigram.py": (
        "2bf3bcd6e208a49b671ac7be553e35f2db5ea619f48fdf58386374617f113149",
        ("BigramLanguageModel",),
    ),
}


def build_model(config, device, *, baseline=False):
    import torch
    from torch import nn
    from torch.nn import functional as F

    filename = "bigram.py" if baseline else "gpt.py"
    expected_hash, names = EXPECTED[filename]
    path = Path(__file__).resolve().parent.parent / filename
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected_hash:
        raise ValueError(f"Original lecture source differs from its pinned hash: {path}")
    tree = ast.parse(source, filename=str(path))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    if tuple(node.name for node in classes) != names:
        raise ValueError("Lecture class layout changed")
    namespace = dict(config, torch=torch, nn=nn, F=F, device=device, vocab_size=256)
    # Only pinned, bundled class definitions are compiled. No input data is executable.
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), "exec"), namespace)
    model_class = namespace[names[-1]]
    return (model_class(256) if baseline else model_class()).to(device)


def encode(text):
    return list(text.encode("utf-8"))


def decode(ids):
    return bytes(ids).decode("utf-8", errors="replace")
