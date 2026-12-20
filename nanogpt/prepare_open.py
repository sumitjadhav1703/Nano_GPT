"""Prepare private, pinned corpora for a matched NanoGPT continuation trial."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import chain, islice
import json
from pathlib import Path
import tempfile

from prepare import DATASET, RUN_01_REVISION, normalize, verify_cache

SIMPLE = "SimpleStories/SimpleStories"
SIMPLE_REVISION = "e63b8adc3b1a1bdc7cac5b500d150b71346b0628"
SOURCES = {
    "tiny": {"dataset": DATASET, "revision": RUN_01_REVISION, "license": "CDLA-Sharing-1.0",
             "training": "train", "held_out": "validation", "text_field": "text"},
    "simple": {"dataset": SIMPLE, "revision": SIMPLE_REVISION, "license": "MIT",
               "training": "train", "held_out": "test", "text_field": "story"},
}
TINY_COUNT, SIMPLE_COUNT, DEV_COUNT = 250_000, 50_000, 500
MIN_BYTES = 280


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).digest()


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            text = json.loads(line)
            if not isinstance(text, str):
                raise ValueError(f"Expected a story string in {path}")
            yield text


def write_split(path, stories, expected):
    sha = hashlib.sha256()
    count, total_bytes = 0, 0
    with path.open("wb") as stream:
        for story in stories:
            line = (json.dumps(story, ensure_ascii=False) + "\n").encode()
            stream.write(line)
            sha.update(line)
            count += 1
            total_bytes += len(story.encode())
    if count != expected:
        raise ValueError(f"{path.name}: collected {count} eligible stories, expected {expected}")
    return {"stories": count, "sha256": sha.hexdigest(), "text_bytes": total_bytes}


def shingles(text):
    words = text.casefold().split()
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


class NearMatches:
    """Find held-out stories sharing at least 80% of their combined five-word shingles."""

    def __init__(self):
        self.index = defaultdict(list)
        self.sizes = []

    def add(self, grams):
        for gram in grams:
            self.index[gram].append(len(self.sizes))
        self.sizes.append(len(grams))

    def matches(self, grams):
        counts = Counter()
        for gram in grams:
            counts.update(self.index.get(gram, ()))
        size = len(grams)
        return {item for item, count in counts.items() if 9 * count >= 4 * (size + self.sizes[item])}


def source_rows(source, purpose):
    from datasets import load_dataset

    spec = SOURCES[source]
    split = spec[purpose]
    if source == "simple":
        prefix = "test" if purpose == "held_out" else "train"
        files = {split: f"data/{prefix}-*.parquet"}
        return load_dataset(spec["dataset"], revision=spec["revision"], data_files=files,
                            split=split, streaming=True)
    return load_dataset(spec["dataset"], revision=spec["revision"], split=split, streaming=True)


def eligible_rows(source, purpose, seen, stats, *, held_out_index=None, excluded_groups=()):
    text_field = SOURCES[source]["text_field"]
    selected_groups = set()
    for row in source_rows(source, purpose):
        stats["rows_read"] += 1
        value = row.get(text_field)
        story = normalize(value) if isinstance(value, str) else ""
        if "\x00" in story or len(story.encode()) < MIN_BYTES:
            stats["invalid_or_short"] += 1
            continue
        key = identity(story)
        if key in seen:
            stats["exact_duplicate"] += 1
            continue
        group = None
        if source == "simple":
            generated = row.get("generation_id")
            if not isinstance(generated, str) or not generated:
                raise ValueError("SimpleStories record is missing its generation ID")
            group = generated.rsplit("-", 1)[0]
            if group in excluded_groups or group in selected_groups:
                stats["held_out_generation_group"] += 1
                continue
        if held_out_index and held_out_index.matches(shingles(story)):
            stats["near_duplicate"] += 1
            continue
        if group and purpose == "held_out":
            selected_groups.add(group)
        seen.add(key)
        yield story, group


def select_holdouts(prior_files, seen, stats):
    candidates = []
    pool = NearMatches()
    for source in SOURCES:
        accepted = 0
        for story, group in eligible_rows(source, "held_out", seen, stats[f"{source}_held_out"]):
            grams = shingles(story)
            if pool.matches(grams):
                stats[f"{source}_held_out"]["near_duplicate"] += 1
                continue
            pool.add(grams)
            candidates.append((source, story, group))
            accepted += 1
            if accepted == 3 * DEV_COUNT:
                break

    overlapping = set()
    for path in prior_files:
        for story in records(path):
            overlapping.update(pool.matches(shingles(story)))

    holdouts = {}
    selected_groups = set()
    index = NearMatches()
    for source in SOURCES:
        unaffected = ((story, group) for i, (tag, story, group) in enumerate(candidates)
                      if tag == source and i not in overlapping)
        selected = list(islice(unaffected, 2 * DEV_COUNT))
        if len(selected) != 2 * DEV_COUNT:
            raise ValueError(f"{source}: too few clean development and final stories")
        stories = [story for story, _ in selected]
        holdouts[f"dev-{source}"], holdouts[f"final-{source}"] = stories[:DEV_COUNT], stories[DEV_COUNT:]
        selected_groups.update(group for _, group in selected if group)
        for story in stories:
            index.add(shingles(story))
    stats["prior_near_duplicates"]["excluded_candidates"] = len(overlapping)
    return holdouts, index, selected_groups


def write_manifest(folder, splits, **metadata):
    document = {"schema": "nanogpt-open-v1", "sources": SOURCES, "revision": RUN_01_REVISION,
                "splits": splits, **metadata}
    (folder / "manifest.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def prepare(out, run1, exclusions):
    legacy = verify_cache(run1, RUN_01_REVISION)
    prior = [run1 / f"{split}.jsonl" for split in legacy["splits"] if split != "train-small"]
    prior.extend(exclusions)
    seen = {identity(story) for path in prior for story in records(path)}
    stats = defaultdict(Counter)
    print(f"Checking prospective holdouts against {len(seen)} previously used stories", flush=True)
    holdouts, index, groups = select_holdouts(prior, seen, stats)
    print(f"Frozen {sum(map(len, holdouts.values()))} holdout stories", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".open-prep-", dir=out.parent) as temp:
        staged = Path(temp) / "corpus"
        for name in ("evaluation", "tiny", "mixed"):
            (staged / name).mkdir(parents=True)
        evaluation = staged / "evaluation"
        sizes = {}
        for name, stories in holdouts.items():
            sizes[name] = write_split(evaluation / f"{name}.jsonl", stories, DEV_COUNT)
        write_manifest(evaluation, sizes,
                       exclusions=[{"file": p.name, "sha256": file_sha256(p)} for p in prior])

        def training_rows(source, exclusion_groups=()):
            for story, _ in eligible_rows(source, "training", seen, stats[f"{source}_training"],
                                          held_out_index=index, excluded_groups=exclusion_groups):
                yield story

        tiny, mixed = staged / "tiny", staged / "mixed"
        tiny_path = tiny / "train-large.jsonl"
        tiny_train = write_split(tiny_path, islice(training_rows("tiny"), TINY_COUNT), TINY_COUNT)
        print(f"Prepared {TINY_COUNT:,} eligible TinyStories", flush=True)
        mixed_stories = chain(islice(records(tiny_path), TINY_COUNT - SIMPLE_COUNT),
                              islice(training_rows("simple", groups), SIMPLE_COUNT))
        mixed_train = write_split(mixed / "train-large.jsonl", mixed_stories, TINY_COUNT)
        print(f"Prepared mixture with {SIMPLE_COUNT:,} eligible SimpleStories", flush=True)
        for folder, training, composition in (
            (tiny, tiny_train, {"tiny": TINY_COUNT}),
            (mixed, mixed_train, {"tiny": TINY_COUNT - SIMPLE_COUNT, "simple": SIMPLE_COUNT}),
        ):
            validation = write_split(folder / "validation.jsonl",
                                     chain(holdouts["dev-tiny"], holdouts["dev-simple"]),
                                     2 * DEV_COUNT)
            write_manifest(folder, {"train-large": training, "validation": validation},
                           composition=composition,
                           evaluation_sha256=file_sha256(evaluation / "manifest.json"))
        (staged / "preparation.json").write_text(json.dumps(stats, indent=2) + "\n")
        verify(staged)
        staged.rename(out)


def verify(out):
    arm_counts = {"train-large": TINY_COUNT, "validation": 2 * DEV_COUNT}
    eval_counts = {f"{phase}-{tag}": DEV_COUNT for phase in ("dev", "final") for tag in SOURCES}
    manifests = {}
    for name, expected in (("tiny", arm_counts), ("mixed", arm_counts), ("evaluation", eval_counts)):
        folder = out / name
        manifest = json.loads((folder / "manifest.json").read_text())
        if (manifest["schema"] != "nanogpt-open-v1" or manifest["sources"] != SOURCES
                or manifest["revision"] != RUN_01_REVISION
                or set(manifest["splits"]) != set(expected)):
            raise ValueError(f"Source pins or split definitions differ in {name}")
        manifests[name] = manifest
        for split, count in expected.items():
            path = folder / f"{split}.jsonl"
            spec = manifest["splits"][split]
            with path.open("rb") as stream:
                sha = hashlib.sha256()
                newline_count = 0
                while chunk := stream.read(1 << 20):
                    sha.update(chunk)
                    newline_count += chunk.count(b"\n")
            if count != newline_count or spec["stories"] != count or sha.hexdigest() != spec["sha256"]:
                raise ValueError(f"Checksum or story count differs for {name}/{split}")
    evaluation = out / "evaluation"
    dev = hashlib.sha256()
    for name in ("dev-tiny", "dev-simple"):
        dev.update((evaluation / f"{name}.jsonl").read_bytes())
    for arm, composition in (("tiny", {"tiny": TINY_COUNT}),
                             ("mixed", {"tiny": TINY_COUNT - SIMPLE_COUNT, "simple": SIMPLE_COUNT})):
        manifest = manifests[arm]
        if (manifest["splits"]["validation"]["sha256"] != dev.hexdigest()
                or manifest["evaluation_sha256"] != file_sha256(evaluation / "manifest.json")
                or manifest["composition"] != composition):
            raise ValueError(f"Evaluation or composition differs for {arm} arm")
    seen = set()
    mixed = records(out / "mixed" / "train-large.jsonl")
    shared = TINY_COUNT - SIMPLE_COUNT
    for split in eval_counts:
        verify_records(records(evaluation / f"{split}.jsonl"), seen)
    tiny = records(out / "tiny" / "train-large.jsonl")
    for left, right in zip(islice(tiny, shared), islice(mixed, shared), strict=True):
        if left != right:
            raise ValueError("Training arms differ in their shared TinyStories prefix")
        verify_story(left, seen)
    verify_records(tiny, seen)
    verify_records(mixed, seen)


def verify_records(stories, seen):
    for story in stories:
        verify_story(story, seen)


def verify_story(story, seen):
    key = identity(story)
    if key in seen or story != normalize(story) or "\x00" in story or len(story.encode()) < MIN_BYTES:
        raise ValueError("Prepared corpus contains a duplicate or invalid story")
    seen.add(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run1", type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        if args.run1 or args.exclude:
            parser.error("--run1 and --exclude apply only when creating a cache")
        verify(args.out)
    else:
        if args.run1 is None or not args.exclude:
            parser.error("provide --run1 and at least one --exclude prior holdout JSONL")
        if args.out.exists():
            parser.error("output already exists, use --verify-only or a fresh path")
        prepare(args.out, args.run1, args.exclude)
    print(f"Verified pinned corpus at {args.out}", flush=True)


if __name__ == "__main__":
    main()
