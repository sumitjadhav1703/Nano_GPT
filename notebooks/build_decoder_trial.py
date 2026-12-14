"""Build a private Run 1 decoding comparison on separate development prompts."""

import argparse
import json
from pathlib import Path

from build_evaluation import cell, render


TRIAL = '''import csv
import random
from time import monotonic

from compare import generate, load, utf8_diagnostics

prompts = (
    "Maya heard a soft knock from inside the picnic basket.",
    "A brown hen refused to leave the swing at the park.",
    "The kitten carried a ribbon all the way to the river.",
    "When the fair closed, Nikhil found a balloon inside his hat.",
    "A tiny pig fell asleep in a basket of clean towels.",
    "Nora saw two fresh footprints across the painted floor.",
    "The shopkeeper put a broken toy train on the shelf.",
    "Rufus shivered under a bench while the rain fell.",
    "Elsa took her lantern into the garden to look for her ring.",
    "The smallest sheep would only eat from Amira's hand.",
    "After dinner, the owl came back with a letter.",
    "On the first day of spring, Jo found a flower growing in a shoe.",
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
started = monotonic()
trials = []
keys = {}
byte_checks = {}
rng = random.Random(2832)
for mode, name in (("gpt", "gpt-large"), ("sft", "sft")):
    model, info = load(INPUT_ROOT / "runs" / name / "best.pt", mode, device)
    for index, prompt in enumerate(prompts, start=1):
        prefix = prompt if mode == "gpt" else f"Continue: {prompt}\\nStory:"
        candidates = [(sampler, generate(model, prefix, device, 4100 + index,
                                         sampler=sampler, block_size=info["config"]["block_size"]))
                      for sampler in ("original", "bounded")]
        rng.shuffle(candidates)
        trial = len(trials) + 1
        keys[trial] = {"checkpoint": name, **dict(zip("AB", (s for s, _ in candidates)))}
        byte_checks[trial] = dict(zip("AB", (utf8_diagnostics(b) for _, b in candidates)))
        trials.append((trial, prompt, *(b.decode("utf-8", errors="replace")
                                        for _, b in candidates)))

with (OUT_ROOT / "decoder-blind.csv").open("w", encoding="utf-8", newline="") as review:
    rows = csv.writer(review)
    rows.writerow(("id", "opening", "A", "B"))
    rows.writerows(trials)
for name, report in (("decoder-key", keys), ("decoder-bytes", byte_checks)):
    (OUT_ROOT / f"{name}.json").write_text(json.dumps(report, indent=2) + "\\n")
print(f"{len(trials)} pairs, {device}, {monotonic() - started:.2f} seconds")
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    notebook = json.loads(render())
    notebook["cells"][0] = cell(
        "markdown",
        "# Run 1 development prompts\n\n"
        "Attach the private Run 1 notebook output. Verify the original artifacts, "
        "then compare the original and bounded samplers on two fixed checkpoints. "
        "Score decoder-blind.csv before reading decoder-key.json.\n",
    )
    notebook["cells"][-1] = cell("code", TRIAL)
    args.out.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
