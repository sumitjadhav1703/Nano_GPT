"""Stream and pin a bounded TinyStories slice. Run on Kaggle or Colab."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

DATASET = "roneneldan/TinyStories"
RUN_01_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
SMALL = 5_000
LARGE = 50_000
EVAL_PER_SPLIT = 500
SPLIT_SIZES = {"train-small": SMALL, "train-large": LARGE,
               "validation": EVAL_PER_SPLIT, "test": EVAL_PER_SPLIT}


def normalize(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n")).strip()


def collect(rows, seen, limit):
    for row in rows:
        story = normalize(row["text"])
        if len(story.encode("utf-8")) < 280:
            continue
        key = hashlib.sha256(" ".join(story.casefold().split()).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        yield story
        limit -= 1
        if not limit:
            return


def write_records(folder, name, stories):
    path = folder / f"{name}.jsonl"
    payload = "".join(json.dumps(story, ensure_ascii=False) + "\n" for story in stories)
    data = payload.encode()
    path.write_bytes(data)
    return {"stories": len(stories), "sha256": hashlib.sha256(data).hexdigest(),
            "text_bytes": sum(len(story.encode()) for story in stories)}


def verify_cache(folder, revision):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["dataset"] != DATASET or manifest["revision"] != revision:
        raise ValueError("Dataset or revision differs from the requested cache")
    splits = manifest["splits"]
    if set(splits) != set(SPLIT_SIZES):
        raise ValueError("Unexpected split names in the cache")
    for name, count in SPLIT_SIZES.items():
        payload = (folder / f"{name}.jsonl").read_bytes()
        if not (hashlib.sha256(payload).hexdigest() == splits[name]["sha256"]
                and payload.count(b"\n") == count == splits[name]["stories"]):
            raise ValueError(f"Dataset checksum or record count mismatch: {name}")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", default=RUN_01_REVISION)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--verify-only", action="store_true",
                        help="Require prepared data and verify it without streaming")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a Hugging Face commit SHA")
    manifest_path = args.out / "manifest.json"
    if args.verify_only or manifest_path.exists():
        try:
            verify_cache(args.out, args.revision)
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.exit(1, f"Invalid dataset cache at {args.out}: {error}. "
                        "Use a valid prepared cache or a fresh --out directory.\n")
        print(f"Verified dataset cache at {args.out} ({args.revision})")
        return
    if any((args.out / f"{name}.jsonl").exists() for name in SPLIT_SIZES):
        parser.error(f"Uncommitted dataset files at {args.out}. Use a fresh --out directory.")

    from datasets import load_dataset

    args.out.mkdir(parents=True, exist_ok=True)

    def rows(split):
        return load_dataset(DATASET, revision=args.revision, split=split, streaming=True)

    seen = set()
    held_out = list(collect(rows("validation"), seen, EVAL_PER_SPLIT * 2))
    training = list(collect(rows("train"), seen, LARGE))
    if len(held_out) != EVAL_PER_SPLIT * 2 or len(training) != LARGE:
        raise RuntimeError("Source has too few unique records")
    splits = {"train-small": training[:SMALL], "train-large": training,
              "validation": held_out[:EVAL_PER_SPLIT], "test": held_out[EVAL_PER_SPLIT:]}
    manifest = {"dataset": DATASET, "revision": args.revision,
                "splits": {name: write_records(args.out, name, stories)
                           for name, stories in splits.items()}}
    temporary = args.out / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)


if __name__ == "__main__":
    main()
