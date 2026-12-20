"""Prepare private, row-matched training arms for the punctuation repair trial."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanogpt"))

from prepare import RUN_01_REVISION, normalize, verify_cache
from prepare_open import NearMatches, file_sha256, identity, records, shingles, write_split


REPLACEMENTS = {mark.encode("utf-8").decode("cp1252"): mark for mark in "‘’“–—…"}
MOJIBAKE = re.compile("|".join(re.escape(fragment) for fragment in REPLACEMENTS))


def repair(text, counts):
    def replace(match):
        mark = REPLACEMENTS[match.group()]
        counts[mark] += 1
        return mark

    return MOJIBAKE.sub(replace, text)


def holdout_index(paths):
    keys = set()
    near = NearMatches()
    inputs = []
    for path in paths:
        digest = file_sha256(path)
        count = 0
        for story in records(path):
            if not normalize(story):
                raise ValueError(f"Blank held-out story: {path.name}")
            count += 1
            for variant in (story, repair(story, Counter())):
                variant = normalize(variant)
                key = identity(variant)
                if key not in keys:
                    keys.add(key)
                    near.add(shingles(variant))
        if not count:
            raise ValueError(f"Empty held-out split: {path.name}")
        inputs.append({"name": path.name, "stories": count, "sha256": digest})
    return keys, near, inputs


def prepare(run1, holdouts, out):
    if out.exists() or out.is_symlink():
        raise ValueError("Use a new output directory for the punctuation trial")
    manifest_path = run1 / "manifest.json"
    manifest_digest = file_sha256(manifest_path)
    legacy = verify_cache(run1, RUN_01_REVISION)
    train_path = run1 / "train-large.jsonl"
    train_info = legacy["splits"]["train-large"]
    holdouts = tuple(dict.fromkeys(path.resolve(strict=True) for path in (
        run1 / "validation.jsonl", run1 / "test.jsonl", *holdouts,
    )))
    held_out, near, held_out_inputs = holdout_index(holdouts)
    control, repaired = [], []
    seen = set()
    marks = Counter({mark: 0 for mark in REPLACEMENTS.values()})
    exclusions = Counter(exact_holdout=0, near_holdout=0, duplicate_training=0, ambiguous_repair=0)
    row_indices = hashlib.sha256()
    changed = 0
    for index, original in enumerate(records(train_path)):
        row_marks = Counter()
        treatment = repair(original, row_marks)
        variants = {normalize(original), normalize(treatment)}
        if "" in variants:
            raise ValueError(f"Blank training story at row {index}")
        keys = {identity(variant) for variant in variants}
        if MOJIBAKE.search(treatment):
            exclusions["ambiguous_repair"] += 1
        elif keys & held_out:
            exclusions["exact_holdout"] += 1
        elif keys & seen:
            exclusions["duplicate_training"] += 1
        elif any(near.matches(shingles(variant)) for variant in variants):
            exclusions["near_holdout"] += 1
        else:
            seen.update(keys)
            row_indices.update(f"{index}\n".encode("ascii"))
            control.append(original)
            repaired.append(treatment)
            changed += original != treatment
            marks.update(row_marks)

    kept = len(control)
    if not kept or kept + sum(exclusions.values()) != train_info["stories"]:
        raise ValueError("Training row selection is empty or does not match the verified cache")
    for path, expected in (
        (manifest_path, manifest_digest), (train_path, train_info["sha256"]),
        *((path, spec["sha256"]) for path, spec in zip(holdouts, held_out_inputs, strict=True)),
    ):
        if file_sha256(path) != expected:
            raise ValueError(f"Input changed during preparation: {path.name}")
    for name in ("validation", "test"):
        if file_sha256(run1 / f"{name}.jsonl") != legacy["splits"][name]["sha256"]:
            raise ValueError(f"Run 1 held-out checksum differs: {name}")

    receipt = {
        "run1_manifest_sha256": manifest_digest,
        "run1_training": train_info,
        "holdouts": held_out_inputs,
        "shared_row_indices_sha256": row_indices.hexdigest(),
        "shared_row_index_format": "zero-based source indices, one ASCII integer per line",
        "kept_stories": kept,
        "changed_stories": changed,
        "replacements_by_mark": marks,
        "exclusions": exclusions,
        "arms": {},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".punctuation-trial-", dir=out.parent) as directory:
        staged = Path(directory) / "arms"
        staged.mkdir(mode=0o700)
        for arm, stories in (("control", control), ("repaired", repaired)):
            folder = staged / arm
            folder.mkdir()
            split = write_split(folder / "train-large.jsonl", stories, kept)
            manifest = {"dataset": legacy["dataset"], "revision": legacy["revision"],
                        "splits": {"train-large": split}}
            path = folder / "manifest.json"
            path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            receipt["arms"][arm] = {"manifest_sha256": file_sha256(path), "train-large": split}
        (staged / "pair-receipt.json").write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise ValueError("Output directory already exists")
        staged.rename(out)
    print(f"Prepared {kept:,} story pairs with {changed:,} repaired treatment rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run1", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path, action="append",
                        help="Previously frozen or fresh held-out JSONL, repeatable")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.run1, args.holdout, args.out)


if __name__ == "__main__":
    main()
