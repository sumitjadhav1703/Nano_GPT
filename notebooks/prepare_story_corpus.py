"""Build a fresh, private whole-story pretraining corpus from pinned sources."""

import argparse
from array import array
from collections import Counter
import hashlib
from itertools import chain, islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanogpt"))

from prepare import RUN_01_REVISION, normalize, verify_cache
from prepare_open import (MIN_BYTES, SOURCES, file_sha256, identity, records,
                          shingles, source_rows, verify, write_split)
from prepare_next_review import historical_groups

TRAIN_COUNTS = {"tiny": 200_000, "simple": 50_000}
VALIDATION_COUNTS = dict.fromkeys(TRAIN_COUNTS, 500)
CONTEXT_TARGETS = 1536
END_MARKER = "\n<END_STORY>"


def common_grams(stories):
    # Without these counts, phrases shared by thousands of stories fill the prefixes and flood the candidates.
    counts = Counter(hash(gram) for story in islice(stories, 0, None, 10) for gram in shingles(story))
    return {digest: count for digest, count in counts.items() if count > 1}


class PrefixMatches:
    """Index prefixes for exact 80% Jaccard checks without storing every shingle."""

    def __init__(self, common=None):
        self.common = common or {}
        self.postings = {}
        self.stories = []
        self.sizes = array("I")

    def prefix(self, grams):
        if not grams:
            return ()
        # The first shared gram must be in both prefixes if at least 80%
        # of each set is shared. This holds for any fixed order, so sort rarest
        # first. Hashes only route to candidates.
        length = len(grams) - (4 * len(grams) + 4) // 5 + 1
        ordered = sorted((self.common.get(hash(gram), 0), hash(gram), gram) for gram in grams)
        return {digest for _, digest, _ in ordered[:length]}

    def add(self, story, grams, prefix):
        row = len(self.stories)
        self.stories.append(story)
        self.sizes.append(len(grams))
        for digest in prefix:
            posting = self.postings.get(digest)
            if posting is None:
                self.postings[digest] = array("I", (row,))
            else:
                posting.append(row)

    def matches(self, grams, prefix):
        size = len(grams)
        candidates = set()
        for digest in prefix:
            candidates.update(self.postings.get(digest, ()))
        for row in candidates:
            other_size = self.sizes[row]
            if 5 * min(size, other_size) < 4 * max(size, other_size):
                continue
            shared = len(grams.intersection(shingles(self.stories[row])))
            if 9 * shared >= 4 * (size + other_size):
                return True
        return False


def evaluation_files(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    expected = {f"{purpose}-{source}" for purpose in ("dev", "final") for source in SOURCES}
    if (manifest.get("schema") != "nanogpt-open-v1" or manifest.get("sources") != SOURCES
            or manifest.get("revision") != RUN_01_REVISION or set(manifest["splits"]) != expected):
        raise ValueError("Historical evaluation manifest does not match the pinned sources")
    paths = {name: folder / f"{name}.jsonl" for name in manifest["splits"]}
    for name, path in paths.items():
        spec = manifest["splits"][name]
        raw = path.read_bytes()
        if (hashlib.sha256(raw).hexdigest() != spec["sha256"]
                or raw.count(b"\n") != spec["stories"]):
            raise ValueError(f"Historical evaluation split has changed: {name}")
    return manifest, paths


def prior_inputs(run1, open_corpus, next_evaluation, exclusions):
    legacy = verify_cache(run1, RUN_01_REVISION)
    verify(open_corpus)
    old_evaluation = open_corpus / "evaluation"
    _, old_paths = evaluation_files(old_evaluation)
    next_manifest, next_paths = evaluation_files(next_evaluation)
    if next_manifest.get("prior_evaluation_sha256") != file_sha256(old_evaluation / "manifest.json"):
        raise ValueError("The next evaluation is not linked to this open corpus")
    for name in ("dev-tiny", "dev-simple"):
        if file_sha256(old_paths[name]) != file_sha256(next_paths[name]):
            raise ValueError(f"The continued development split has changed: {name}")
    required = {sha for name, sha in next_manifest["historical_input_sha256"].items()
                if name.startswith("extra-")}
    if not required.issubset({file_sha256(path) for path in exclusions}):
        raise ValueError("Required historical exclusion files were not supplied")

    old_mixed = open_corpus / "mixed"
    mixed_manifest = json.loads((old_mixed / "manifest.json").read_bytes())
    training = old_mixed / "train-large.jsonl"
    simple_train = islice(records(training), mixed_manifest["composition"]["tiny"], None)
    train_groups = historical_groups(simple_train, "training")
    simple_validation = chain.from_iterable(
        records(paths[name]) for paths in (old_paths, next_paths) for name in ("dev-simple", "final-simple")
    )
    validation_groups = historical_groups(simple_validation, "held_out")

    paths = {f"run1/{name}": run1 / f"{name}.jsonl"
             for name in legacy["splits"] if name != "train-small"}
    paths.update({"open/tiny-training": open_corpus / "tiny" / "train-large.jsonl", "open/mixed-training": training})
    paths.update({f"open/evaluation/{name}": path for name, path in old_paths.items()})
    paths.update({f"next/evaluation/{name}": path for name, path in next_paths.items()})
    paths.update({f"extra-{i}/{path.name}": path for i, path in enumerate(exclusions, 1)})
    return paths, train_groups, validation_groups


def new_rows(source, purpose, limit, index, seen, blocked_groups, groups, stats):
    field = SOURCES[source]["text_field"]
    for row in source_rows(source, purpose):
        stats["rows_read"] += 1
        story = row.get(field)
        story = normalize(story) if isinstance(story, str) else ""
        encoded = len(story.encode("utf-8"))
        if (encoded < MIN_BYTES or "\x00" in story or END_MARKER.strip() in story
                or not story.rstrip('”’"\')]»').endswith((".", "!", "?", "…"))):
            stats["incomplete_or_invalid"] += 1
            continue
        if encoded + len(END_MARKER.encode("utf-8")) > CONTEXT_TARGETS + 1:
            stats["unsupported_context"] += 1
            continue
        group = None
        if source == "simple":
            value = row.get("generation_id")
            if not isinstance(value, str) or not value.rpartition("-")[0]:
                raise ValueError("Pinned SimpleStories row has no generation group")
            group = value.rsplit("-", 1)[0]
            if group in blocked_groups or (purpose == "held_out" and group in groups):
                stats["excluded_generation_group"] += 1
                continue
        key = identity(story)
        if key in seen:
            stats["exact_duplicate"] += 1
            continue
        grams = shingles(story)
        prefix = index.prefix(grams)
        if index.matches(grams, prefix):
            stats["near_duplicate"] += 1
            continue
        seen.add(key)
        index.add(story, grams, prefix)
        if group:
            groups.add(group)
        stats["accepted"] += 1
        if stats["accepted"] % 10_000 == 0:
            print(f"{purpose}/{source}: accepted {stats['accepted']:,} stories from {stats['rows_read']:,} rows",
                  flush=True)
        yield story
        if stats["accepted"] == limit:
            return
    raise ValueError(f"{purpose}/{source}: only {stats['accepted']:,}/{limit:,} eligible stories; {dict(stats)}")


def write_json(path, document):
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(run1, open_corpus, next_evaluation, exclusions, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")
    paths, old_train_groups, old_validation_groups = prior_inputs(run1, open_corpus, next_evaluation, exclusions)
    old_groups = old_train_groups | old_validation_groups
    historical = {name: file_sha256(path) for name, path in paths.items()}
    common = common_grams(normalize(story) for path in paths.values() for story in records(path))
    print(f"Counted {len(common):,} common five-word phrases", flush=True)
    seen = set()
    index = PrefixMatches(common)
    for name, path in paths.items():
        for story in records(path):
            story = normalize(story)
            key = identity(story)
            if key in seen:
                continue
            seen.add(key)
            grams = shingles(story)
            index.add(story, grams, index.prefix(grams))
        print(f"Indexed {name}. Historical story identities: {len(seen):,}", flush=True)

    validation_groups, training_groups = set(), set()
    stats = {purpose: {source: Counter(accepted=0) for source in SOURCES}
             for purpose in ("training", "held_out")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".story-pretrain-", dir=out.parent) as temp:
        staged = Path(temp) / "corpus"
        staged.mkdir()
        dev = chain.from_iterable(
            new_rows(source, "held_out", count, index, seen, old_groups, validation_groups, stats["held_out"][source])
            for source, count in VALIDATION_COUNTS.items()
        )
        validation = write_split(staged / "validation.jsonl", dev, sum(VALIDATION_COUNTS.values()))
        train = chain.from_iterable(
            new_rows(source, "training", count, index, seen, old_groups | validation_groups,
                     training_groups, stats["training"][source])
            for source, count in TRAIN_COUNTS.items()
        )
        training = write_split(staged / "train.jsonl", train, sum(TRAIN_COUNTS.values()))
        if (training_groups & (old_groups | validation_groups) or validation_groups & old_groups
                or len(validation_groups) != VALIDATION_COUNTS["simple"]):
            raise ValueError("SimpleStories generation groups cross a corpus boundary")
        if any(file_sha256(path) != historical[name] for name, path in paths.items()):
            raise ValueError("Historical input changed during preparation")

        write_json(staged / "simple-groups.json", {
            "training": sorted(training_groups), "validation": sorted(validation_groups),
        })
        write_json(staged / "validation-manifest.json", {
            "schema": "nanogpt-story-validation-v1", "sources": SOURCES,
            "source_counts": VALIDATION_COUNTS, "splits": {"validation": validation},
            "simple_group_count": len(validation_groups),
        })
        write_json(staged / "manifest.json", {
            "schema": "nanogpt-story-pretrain-v1", "sources": SOURCES,
            "splits": {"train": training, "validation": validation},
            "source_counts": {"train": TRAIN_COUNTS, "validation": VALIDATION_COUNTS},
            "maximum_target_bytes_per_story": CONTEXT_TARGETS, "terminal_marker": END_MARKER,
            "historical_input_sha256": historical, "exclusion_stats": stats,
            "validation_manifest_sha256": file_sha256(staged / "validation-manifest.json"),
            "simple_groups_sha256": file_sha256(staged / "simple-groups.json"),
            "simple_group_counts": {"historical_training": len(old_train_groups),
                                    "historical_validation": len(old_validation_groups),
                                    "training": len(training_groups), "validation": len(validation_groups)},
        })
        lock = out.parent / f".{out.name}.publish"
        lock.mkdir()
        try:
            if out.exists() or out.is_symlink():
                raise FileExistsError(f"Output already exists: {out}")
            staged.rename(out)
        finally:
            lock.rmdir()

    print(f"Committed {training['stories']:,} train and {validation['stories']:,} validation stories", flush=True)
    print(f"Manifest SHA-256 {file_sha256(out / 'manifest.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run1", required=True, type=Path)
    parser.add_argument("--open-corpus", required=True, type=Path)
    parser.add_argument("--next-evaluation", required=True, type=Path)
    parser.add_argument("--exclude", required=True, action="append", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.run1, args.open_corpus, args.next_evaluation, args.exclude, args.out)


if __name__ == "__main__":
    main()
