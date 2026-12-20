"""Freeze a release holdout against verified NanoGPT training and evaluation data."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanogpt"))

from prepare import RUN_01_REVISION, normalize, verify_cache
from prepare_open import (DEV_COUNT, SOURCES, NearMatches, eligible_rows, file_sha256,
                          identity, records, shingles, source_rows, verify, write_manifest,
                          write_split)


def historical_groups(stories, purpose):
    expected = {identity(story) for story in stories}
    matched, groups = set(), set()
    for row in source_rows("simple", purpose):
        story = row.get(SOURCES["simple"]["text_field"])
        if not isinstance(story, str):
            continue
        key = identity(normalize(story))
        if key in expected:
            generation = row.get("generation_id")
            if not isinstance(generation, str) or not generation:
                raise ValueError("Historical SimpleStories record has no generation ID")
            matched.add(key)
            groups.add(generation.rsplit("-", 1)[0])
    if matched != expected:
        raise ValueError(f"Pinned SimpleStories {purpose} is missing {len(expected - matched)} historical stories")
    return groups


def select_stories(source, prior, seen, groups, accepted_index, stats):
    rows = eligible_rows(source, "held_out", seen, stats, excluded_groups=groups)
    accepted = []
    while len(accepted) < DEV_COUNT:
        chunk = list(islice(rows, 3 * DEV_COUNT))
        if not chunk:
            raise ValueError(f"{source}: too few disjoint stories at the pinned revision")
        batch = []
        index = NearMatches()
        for story, _ in chunk:
            # The first 48 characters plus the instruction can occupy at most
            # 128 bytes, leaving room for the same 128 response bytes in either format.
            if len(story[:48].encode()) + len(b"Continue: \nStory:") > 128:
                stats["unsupported_context"] += 1
                continue
            grams = shingles(story)
            index.add(grams)
            batch.append((story, grams))
        if not batch:
            continue

        overlap = set()
        for path in prior.values():
            for story in records(path):
                overlap.update(index.matches(shingles(story)))
        stats["near_duplicate_historical"] += len(overlap)
        for position, (story, grams) in enumerate(batch):
            if position in overlap:
                continue
            if accepted_index.matches(grams):
                stats["near_duplicate_fresh"] += 1
                continue
            accepted_index.add(grams)
            accepted.append(story)
            if len(accepted) == DEV_COUNT:
                break
    return accepted


def freeze(run1, open_corpus, prior_evaluation, exclusions, out):
    if out.exists():
        raise ValueError("Use a new output directory for the release holdout")
    legacy = verify_cache(run1, RUN_01_REVISION)
    verify(open_corpus)
    evaluation_manifest = prior_evaluation / "manifest.json"
    evaluation_hash = file_sha256(evaluation_manifest)
    if evaluation_hash != file_sha256(open_corpus / "evaluation" / "manifest.json"):
        raise ValueError("Prior evaluation must match the verified open corpus")
    old_splits = json.loads(evaluation_manifest.read_bytes())["splits"]

    prior = {f"run1/{name}": run1 / f"{name}.jsonl" for name in legacy["splits"] if name != "train-small"}
    for name, spec in old_splits.items():
        split = prior_evaluation / f"{name}.jsonl"
        if file_sha256(split) != spec["sha256"]:
            raise ValueError(f"Prior evaluation split changed: {name}")
        prior[f"old-evaluation/{name}"] = split
    for arm in ("tiny", "mixed"):
        prior[f"{arm}/training"] = open_corpus / arm / "train-large.jsonl"
    prior.update({f"extra-{index}/{file.name}": file for index, file in enumerate(exclusions, 1)})
    prior_hashes = {name: file_sha256(path) for name, path in prior.items()}
    seen = {identity(story) for path in prior.values() for story in records(path)}

    mixed = json.loads((open_corpus / "mixed" / "manifest.json").read_bytes())
    simple_training = islice(records(prior["mixed/training"]), mixed["composition"]["tiny"], None)
    train_groups = historical_groups(simple_training, "training")
    held_out = (story for phase in ("dev", "final") for story in records(prior[f"old-evaluation/{phase}-simple"]))
    evaluation_groups = historical_groups(held_out, "held_out")
    exclusion_stats = {source: Counter() for source in SOURCES}
    accepted_index = NearMatches()

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".next-review-", dir=out.parent) as directory:
        staged = Path(directory) / "evaluation"
        staged.mkdir()
        specs = {}
        for source in SOURCES:
            dev, final = f"dev-{source}", f"final-{source}"
            shutil.copyfile(prior[f"old-evaluation/{dev}"], staged / f"{dev}.jsonl")
            specs[dev] = old_splits[dev]
            groups = train_groups | evaluation_groups if source == "simple" else ()
            stories = select_stories(source, prior, seen, groups, accepted_index, exclusion_stats[source])
            specs[final] = write_split(staged / f"{final}.jsonl", stories, DEV_COUNT)
            print(f"Froze {len(stories)} fresh {source} stories", flush=True)
        write_manifest(staged, specs, prior_evaluation_sha256=evaluation_hash,
                       historical_input_sha256=prior_hashes, exclusions=exclusion_stats,
                       excluded_simple_training_groups=len(train_groups),
                       excluded_simple_evaluation_groups=len(evaluation_groups),
                       excluded_simple_group_union=len(train_groups | evaluation_groups))
        staged.rename(out)
    print(f"Evaluation manifest SHA-256 {file_sha256(out / 'manifest.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-evaluation", type=Path, required=True)
    parser.add_argument("--run1", type=Path, required=True)
    parser.add_argument("--open-corpus", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, required=True, action="append",
                        help="Additional historical training or holdout JSONL")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output directory")
    freeze(args.run1, args.open_corpus, args.prior_evaluation, args.exclude, args.out)


if __name__ == "__main__":
    main()
