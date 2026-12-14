"""Build a private Kaggle/Colab notebook for recovering and evaluating Run 1."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "notebooks/NanoGPT-Evaluate-Run-01.ipynb"
BUNDLED = (
    "gpt.py", "bigram.py", "nanogpt/model.py", "nanogpt/prepare.py",
    "nanogpt/train.py", "nanogpt/compare.py",
)

CONFIG = '''from pathlib import Path

# Attach the private Run 1 output on Kaggle, or extract it to this directory on Colab.
# A custom path should point to the directory containing data/ and runs/.
INPUT_ROOT = None
OUT_ROOT = (
    Path("/kaggle/working/run-01-review") if Path("/kaggle/working").exists()
    else Path("/content/run-01-review")
)
SAMPLER = "original"  # Set to "bounded" only after the original comparison.

if INPUT_ROOT is None:
    roots = [path for path in Path("/kaggle/input").rglob("tinyverse-run")
             if (path / "data/manifest.json").is_file()]
    if len(roots) != 1:
        raise RuntimeError("Set INPUT_ROOT to the recovered Run 1 directory")
    INPUT_ROOT = roots[0]
INPUT_ROOT = Path(INPUT_ROOT)
OUT_ROOT = Path(OUT_ROOT)
'''

VERIFY = '''import hashlib
import json
import math
import sys

import torch

sys.path.insert(0, str(code_root / "nanogpt"))
from model import EXPECTED, build_model
from prepare import DATASET, EVAL_PER_SPLIT, LARGE, SMALL, normalize
from train import BATCH, CONFIG, SEED

RUN_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
RUN_MANIFEST_SHA256 = "73052d622d91d216b29f111e8ce391b2bb7a19974446e2ce36a29bd1be3a9a82"


def require(check, message):
    if not check:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_data(root):
    data_path = root / "data"
    manifest_path = data_path / "manifest.json"
    manifest_sha = sha256(manifest_path)
    require(manifest_sha == RUN_MANIFEST_SHA256, "Manifest checksum does not match Run 1")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest["dataset"] == DATASET and manifest["revision"] == RUN_REVISION,
            "Corpus identity does not match Run 1")
    sizes = {"train-small": SMALL, "train-large": LARGE,
             "validation": EVAL_PER_SPLIT, "test": EVAL_PER_SPLIT}
    require(set(manifest["splits"]) == set(sizes), "Unexpected corpus splits")
    hashes = {"data/manifest.json": manifest_sha}
    identities = {}
    for split, count in sizes.items():
        path = data_path / f"{split}.jsonl"
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        hashes[path.relative_to(root).as_posix()] = digest
        recorded = manifest["splits"][split]
        require(digest == recorded["sha256"], f"Checksum mismatch for {split}")
        stories = [json.loads(row) for row in payload.splitlines()]
        require(len(stories) == count == recorded["stories"], f"Wrong count for {split}")
        lengths = [len(story.encode("utf-8")) for story in stories]
        require(min(lengths) >= 280 and sum(lengths) == recorded["text_bytes"],
                f"Invalid byte lengths for {split}")
        require(all(normalize(story) == story for story in stories),
                f"Unexpected text normalization for {split}")
        keys = [" ".join(story.casefold().split()) for story in stories]
        require(len(set(keys)) == count, f"Duplicates in {split}")
        identities[split] = keys
    require(identities["train-small"] == identities["train-large"][:SMALL],
            "Small split is not the prefix of the large split")
    training, validation, test = map(set, (identities[name] for name in
                                          ("train-large", "validation", "test")))
    require(training.isdisjoint(validation) and training.isdisjoint(test)
            and validation.isdisjoint(test), "Corpus split overlap")
    return manifest, hashes


def verify_runs(root, manifest, hashes):
    configs = {"bigram": ("bigram", "large", 2500), "gpt-small": ("gpt", "small", 2500),
               "gpt-large": ("gpt", "large", 2500), "sft": ("sft", "large", 400)}
    summary = {}
    for name, (mode, size, steps) in configs.items():
        folder = root / "runs" / name
        for file in ("best.pt", "last.pt", "metrics.json", "sample.txt"):
            path = folder / file
            hashes[path.relative_to(root).as_posix()] = sha256(path)
        source = "bigram.py" if mode == "bigram" else "gpt.py"
        signature = {"config": CONFIG, "mode": mode, "size": size, "batch_size": BATCH,
                     "seed": SEED, "data": manifest, "source_sha256": EXPECTED[source][0]}
        if mode == "sft":
            signature["init_sha256"] = hashes["runs/gpt-large/best.pt"]
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        require(last["signature"] == signature, f"Resume signature mismatch for {name}")
        require(all(best.get(key) == value for key, value in signature.items()),
                f"Inference signature mismatch for {name}")
        model = build_model(CONFIG, torch.device("cpu"), baseline=mode == "bigram")
        model.load_state_dict(last["weights"], strict=True)
        model.load_state_dict(best["weights"], strict=True)

        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        require(last["step"] == steps and last["history"] == metrics["history"]
                and last["history"][-1]["step"] == steps,
                f"Resume step or training history mismatch for {name}")
        selected = min(last["history"], key=lambda entry: entry["validation_loss"])
        require(metrics["mode"] == mode and metrics["size"] == size
                and metrics["parameters"] == sum(p.numel() for p in model.parameters())
                and metrics["best_step"] == best["step"] == selected["step"]
                and metrics["best_validation_loss"] == last["best"] == selected["validation_loss"]
                and math.isfinite(last["best"]), f"Inference and metrics mismatch for {name}")
        if mode != "sft":
            require(math.isfinite(metrics["test_bits_per_byte"]), f"Missing test score for {name}")
        sample = (folder / "sample.txt").read_text(encoding="utf-8")
        require(bool(sample.strip()), f"Empty sample for {name}")
        summary[name] = {"completed_steps": steps,
                         **{key: value for key, value in metrics.items() if key != "history"}}
    return summary


manifest, hashes = verify_data(INPUT_ROOT)
metrics = verify_runs(INPUT_ROOT, manifest, hashes)
evidence = {"dataset": manifest, "sha256": hashes, "metrics": metrics,
            "checkpoint_cpu_load": "strict", "pytorch": torch.__version__}
OUT_ROOT.mkdir(parents=True, exist_ok=True)
(OUT_ROOT / "recovery.json").write_text(json.dumps(evidence, indent=2) + "\\n", encoding="utf-8")
print(json.dumps(evidence, indent=2))
'''

COMPARE = '''import subprocess
from time import monotonic

base = INPUT_ROOT / "runs/gpt-large/best.pt"
sft = INPUT_ROOT / "runs/sft/best.pt"
for prompt_format in ("intended", "shared"):
    comparison = OUT_ROOT / f"{SAMPLER}-{prompt_format}"
    started = monotonic()
    subprocess.run(
        [sys.executable, str(code_root / "nanogpt/compare.py"),
         "--base", str(base), "--sft", str(sft), "--out", str(comparison),
         "--prompt-format", prompt_format, "--sampler", SAMPLER],
        check=True,
    )
    print(f"{prompt_format}: wall time {monotonic() - started:.2f} seconds")
'''


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        compile(source, "<notebook cell>", "exec")
        result.update(execution_count=None, outputs=[])
    return result


def render():
    sources = {name: (ROOT / name).read_bytes() for name in BUNDLED}
    install = f"""from tempfile import TemporaryDirectory

code_directory = TemporaryDirectory()
code_root = Path(code_directory.name)
for name, source in {sources!r}.items():
    path = code_root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(source)
"""
    instructions = """# NanoGPT Run 1 recovery and evaluation

Keep this notebook private. Use Kaggle or Colab cloud compute with PyTorch installed.
Attach the original private notebook output or set `INPUT_ROOT` to extracted artifacts.
This notebook runs inference only. A free CUDA accelerator can speed up generation.

Review each `blind-review.csv` before opening its `answer-key.json`.
`utf8-report.json` provides blinded byte-level diagnostics.
"""
    notebook = {
        "cells": [cell("markdown", instructions), cell("code", CONFIG), cell("code", install),
                  cell("code", VERIFY), cell("code", COMPARE)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 4,
    }
    return (json.dumps(notebook, indent=1) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Ensure notebook and source match")
    args = parser.parse_args()
    notebook = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_bytes() != notebook:
            parser.exit(1, f"Notebook is out of date: {OUTPUT}\n")
    else:
        OUTPUT.write_bytes(notebook)


if __name__ == "__main__":
    main()
