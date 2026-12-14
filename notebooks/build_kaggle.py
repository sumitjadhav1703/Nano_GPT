"""Generate the self-contained NanoGPT cloud notebook from the current sources."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "notebooks/NanoGPT-Kaggle.ipynb"
BUNDLED = (
    "gpt.py", "bigram.py", "nanogpt/app.py", "nanogpt/model.py",
    "nanogpt/prepare.py", "nanogpt/train.py", "nanogpt/requirements-cloud.txt",
    "nanogpt/compare.py",
)

CONFIG = '''from pathlib import Path

# Run one phase: "smoke", "train", or "evaluate".
PHASE = "smoke"
RUN_NAME = "gpt-large"
STEP_CAP = None
RESUME = False

# For continuation, set RESUME=True and optionally set RESUME_SOURCE to a prior
# run directory. This copies it to a new writable directory before training.
RESUME_SOURCE = None

# For SFT, the default initialization is the gpt-large run in RUNS_DIR.
SFT_INIT = None

# For evaluation, CHECKPOINT may point to a best.pt file or a run directory.
CHECKPOINT = None

# Override DATA_DIR for prepared data. Set REVISION explicitly for a newer
# TinyStories commit. The default is the exact Run 1 revision.
REVISION = None
WORKSPACE = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/content")
WORKSPACE = WORKSPACE / "tinyverse-run"
DATA_DIR = WORKSPACE / "data"
RUNS_DIR = WORKSPACE / "runs"
'''

PHASES = '''import shutil
import subprocess
import sys

import torch

if not torch.cuda.is_available():
    raise RuntimeError("Select a free Kaggle or Colab CUDA accelerator")

print(torch.cuda.get_device_name())
if PHASE not in {"smoke", "train", "evaluate"}:
    raise ValueError(f"Unknown phase: {PHASE}")
DATA_DIR, RUNS_DIR = Path(DATA_DIR), Path(RUNS_DIR)
PREPARE = source_root / "nanogpt/prepare.py"
TRAIN = source_root / "nanogpt/train.py"


def python(script, *args):
    return subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


runs = {
    "bigram": ("bigram", "large", 2500, 250),
    "gpt-small": ("gpt", "small", 2500, 250),
    "gpt-large": ("gpt", "large", 2500, 250),
    "sft": ("sft", "large", 400, 100),
}
if RUN_NAME not in runs:
    raise ValueError(f"Unknown run: {RUN_NAME}")

prepare_args = ["--out", DATA_DIR]
if REVISION is not None:
    prepare_args.extend(("--revision", REVISION))
if PHASE == "evaluate":
    prepare_args.append("--verify-only")
elif not (DATA_DIR / "manifest.json").exists():
    python("-m", "pip", "install", "-q", "-r", source_root / "nanogpt/requirements-cloud.txt")
python(PREPARE, *prepare_args)

if PHASE == "smoke":
    folder = RUNS_DIR / "smoke"
    arguments = ["--data", DATA_DIR, "--out", folder, "--size", "small", "--eval-every", 10]
    if not (folder / "checkpoint.json").exists() and not (folder / "last.pt").exists():
        python(TRAIN, *arguments, "--steps", 10)
    python(TRAIN, *arguments, "--steps", 20, "--resume")
elif PHASE == "train":
    folder = RUNS_DIR / RUN_NAME
    mode, size, default_steps, eval_every = runs[RUN_NAME]
    steps = default_steps if STEP_CAP is None else STEP_CAP
    arguments = ["--data", DATA_DIR, "--out", folder, "--mode", mode, "--size", size,
                 "--steps", steps, "--eval-every", eval_every]
    if mode == "sft":
        init = RUNS_DIR / "gpt-large" if SFT_INIT is None else Path(SFT_INIT)
        arguments.extend(("--init", init))
    if RESUME_SOURCE is not None:
        if not RESUME:
            raise ValueError("Set RESUME=True to copy and resume an existing run")
        if not folder.exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=folder.parent) as staging:
                copy = Path(staging) / "run"
                shutil.copytree(Path(RESUME_SOURCE), copy)
                copy.rename(folder)
        elif not ((folder / "checkpoint.json").is_file()
                  or ((folder / "best.pt").is_file() and (folder / "last.pt").is_file())):
            raise ValueError(f"Existing destination has no resumable checkpoint: {folder}")
    if RESUME:
        arguments.append("--resume")
    python(TRAIN, *arguments)
else:
    checkpoint = RUNS_DIR / RUN_NAME if CHECKPOINT is None else Path(CHECKPOINT)
    python(TRAIN, "--data", DATA_DIR, "--out", RUNS_DIR / "evaluations" / RUN_NAME,
           "--evaluate-only", checkpoint)
'''


def render():
    sources = {name: (ROOT / name).read_bytes() for name in BUNDLED}
    install = f"""from tempfile import TemporaryDirectory

source_directory = TemporaryDirectory()
source_root = Path(source_directory.name)
for name, contents in {sources!r}.items():
    path = source_root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
"""
    instructions = """# NanoGPT cloud runner

Use a free Kaggle or Colab CUDA runtime. Default smoke trains 10 steps and resumes to 20.
Set the phase and paths before running the notebook. Enable Internet for a fresh corpus,
or attach the previously prepared data. Keep training outputs and optimizer checkpoints
in private storage. The adapter loads only the pinned lecture model definitions.
"""
    cells = [{"cell_type": "markdown", "metadata": {}, "source": instructions.splitlines(True)}]
    for source in (CONFIG, install, PHASES):
        compile(source, "<Kaggle cell>", "exec")
        cells.append({"cell_type": "code", "metadata": {}, "source": source.splitlines(True),
                      "execution_count": None, "outputs": []})
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"}, "accelerator": "GPU"},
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
