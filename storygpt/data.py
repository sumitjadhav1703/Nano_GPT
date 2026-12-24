"""Build the version 2 training folder from pinned local source files. Run on a Kaggle CPU machine.

    python -m storygpt.data --luna LUNA --tiny TINY --simple SIMPLE --embargo FILE SHA256 --out OUT

LUNA, TINY and SIMPLE are local copies of the dataset repositories, with their original file layout.
The result does not depend on the number of workers.
"""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import batched
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .checks import WORD
from .names import FEMALE, MALE, UNISEX
from .requests import build_example, plain_text
from .tokenizer import END, PAD, REQUEST, STORY, StoryTokenizer, train_tokenizer

SCHEMA = "storygpt-data-v1"
SOURCES = {
    "luna": {"dataset": "kingoftheberries/tinystories-summaries-gpt-5.6-luna", "license": "CDLA-Sharing-1.0",
             "revision": "cf247dbac2b8012a2abebbbdea6c6f1faa256ddb"},
    "tiny": {"dataset": "roneneldan/TinyStories", "license": "CDLA-Sharing-1.0",
             "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"},
    "simple": {"dataset": "SimpleStories/SimpleStories", "license": "MIT",
               "revision": "e63b8adc3b1a1bdc7cac5b500d150b71346b0628"},
}
ROW = 513
WINDOW = 4_096
BATCH = 1_000
NAMES = FEMALE | MALE | UNISEX

_THE_END = re.compile(r"(?:\n+|(?<=[.!?\"'])\s+)the end[.!]*\Z", re.I)
_CHATTER = re.compile(
    r"\A(?:sure\b[!,.]|certainly\b[!,.]|(?:here(?:'s| is| are)|possible) [^\n]{0,60}\bstor(?:y|ies)\b)"
    r"|^(?:title|story|summary|words|features|request|assistant|user|chapter \w+) ?:|\bas an ai\b|\blanguage model\b"
    r"|\bto be continued\b|https?:|\bwww\.|^ ?(?:-|\d+[.)] )|[*#_`~<>|\\\[\]{}]", re.I | re.M)


def clean_story(raw, length=(100, 200)):
    """Return (story, None), or (None, reason) when the story should not be used. `length` is in words."""
    if not isinstance(raw, str):
        return None, "not_text"
    text = _THE_END.sub("", plain_text(raw))
    if re.search(r"[^\n\x20-\x7e]", text):
        return None, "characters"
    if _CHATTER.search(text):
        return None, "chatter_or_markdown"
    if re.search(r"\w\n+[A-Z]|\w\n{2,}", text):
        return None, "heading"
    text = re.sub(r"(?<=[^.!?\"')\n])\n+", " ", text)
    text = re.sub(r"\n+", "\n\n", text)
    words = WORD.findall(text.casefold())
    if not length[0] <= len(words) <= length[1]:
        return None, "word_count"
    if not re.match(r"[\"'(]*[A-Z]", text):
        return None, "start"
    if not re.search(r"(?<!\.\.)[.!?][\"')]*\Z", text):
        return None, "ending"
    sentences = Counter(part.casefold() for part in re.split(r"(?<=[.!?])[\"']?\s+", text) if part.count(" ") > 1)
    groups = list(zip(words, words[1:], words[2:], words[3:]))
    if max(sentences.values(), default=0) > 3 or len(set(groups)) < .75 * len(groups):
        return None, "repetition"
    return text, None


def story_key(text):
    """A 64-bit identity that ignores case, spacing and punctuation."""
    words = " ".join(WORD.findall(plain_text(text).casefold()))
    return int.from_bytes(hashlib.blake2b(words.encode("utf-8", "replace"), digest_size=8).digest(), "big")


def shingles(text):
    """Five-word groups. First names count as equal, because a swapped name must not hide a copy."""
    words = ["*" if word.split("'")[0] in NAMES else word.casefold() for word in WORD.findall(text)]
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


class NearMatches:
    """Find stories that share at least 80% of their combined five-word groups with a held-out story."""

    def __init__(self, stories=()):
        self.index = defaultdict(list)
        self.sizes = []
        for story in stories:
            self.add(story)

    def add(self, story):
        groups = shingles(story)
        for group in groups:
            self.index[group].append(len(self.sizes))
        self.sizes.append(len(groups))

    def matches(self, story):
        groups = shingles(story)
        counts = Counter(item for group in groups & self.index.keys() for item in self.index[group])
        return any(9 * count >= 4 * (len(groups) + self.sizes[item]) for item, count in counts.items())


def _words(text):
    return " ".join(WORD.findall(text.casefold().replace("’", "'")))


class Embargo:
    """The version 1 rule: drop a document that has a topic and its constraint, in the request or the story."""

    def __init__(self, path):
        document = json.loads(Path(path).read_bytes())
        if not isinstance(document, list):
            raise ValueError("The embargo must be a JSON list")
        self.pairs = []
        for row in document:
            if not isinstance(row, dict) or row.keys() != {"topic", "constraint"}:
                raise ValueError("An embargo entry needs a topic and a constraint only")
            pair = []
            for value in (row["topic"], row["constraint"]):
                phrases = [value] if isinstance(value, str) else value
                if (not isinstance(phrases, list) or not phrases
                        or not all(isinstance(phrase, str) and _words(phrase) for phrase in phrases)):
                    raise ValueError("An embargo entry needs literal phrases")
                pair.append([f" {_words(phrase)} " for phrase in phrases])
            self.pairs.append(pair)

    def hits(self, request, story):
        text = f" {_words(request or '')} {_words(story)} "
        return any(any(phrase in text for phrase in topics) and any(phrase in text for phrase in constraints)
                   for topics, constraints in self.pairs)


def pack(documents, window=WINDOW, row=ROW):
    """Yield rows of `row` tokens that hold whole documents.

    Each row starts with the oldest waiting document. One or two others that fill the row best join it.
    """
    documents = iter(documents)
    waiting = defaultdict(deque)  # length: entries, oldest first
    order = deque()
    lengths = 0  # bit n is set while a document of length n is waiting
    count = 0

    def longest(room):
        return (lengths & ((1 << (room + 1)) - 1)).bit_length() - 1 if room > 0 else -1

    def take(length):
        nonlocal lengths, count
        entry = waiting[length].popleft()
        document, entry[0] = entry[0], None
        count -= 1
        if not waiting[length]:
            lengths &= ~(1 << length)
        return document

    while True:
        while count < window and (document := next(documents, None)) is not None:
            if not 0 < len(document) <= row:
                raise ValueError(f"A document of {len(document)} tokens does not fit a row")
            entry = [document]
            waiting[len(document)].append(entry)
            order.append(entry)
            lengths |= 1 << len(document)
            count += 1
        while order and order[0][0] is None:
            order.popleft()
        if not order:
            return
        chosen = [take(len(order[0][0]))]
        room = row - len(chosen[0])
        while (single := longest(room)) > 0:
            best = room - single, (single,)
            shorter = lengths & ((1 << (room // 2 + 1)) - 1)
            while shorter:
                low = (shorter & -shorter).bit_length() - 1
                shorter &= shorter - 1
                high = longest(room - low)
                if high > low or high == low and len(waiting[low]) > 1:
                    best = min(best, (room - low - high, (low, high)))
            chosen += map(take, best[1])
            room = best[0]
        yield np.concatenate([*chosen, np.full(room, PAD, dtype=np.uint16)])


# Work that runs in the worker processes. _state holds what one stage needs.
_state = {}


def _start(held_out=None, embargo=None, tokenizer=None):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _state.update(near=NearMatches(held_out or ()), embargo=embargo,
                  tokenizer=tokenizer and StoryTokenizer.load(tokenizer))


def _keys(texts):
    return [story_key(text) for text in texts]


def _clean(texts):
    """[(story, its key, reason, key of the raw text)]"""
    results = []
    for raw in texts:
        story, reason = clean_story(raw)
        if story and _state["embargo"].hits(None, story):
            reason = "embargo"
        elif story and _state["near"].matches(story):
            reason = "near_duplicate_of_validation"
        results.append((story, story and story_key(story), reason, story_key(raw if isinstance(raw, str) else "")))
    return results


def _examples(task):
    """Examples that respect the embargo, or None in their place."""
    label, held_out, items = task
    examples = (build_example(story, random.Random(f"{label}:{key}"), summary, held_out) for key, story, summary in items)
    return [None if _state["embargo"].hits(example.request, example.story) else example for example in examples]


def _documents(task):
    """(tokens end to end, lengths, text bytes, counts) for the examples of one batch."""
    kept = [example for example in _examples(task) if example]
    stats = Counter(embargo=len(task[2]) - len(kept), documents=len(kept))
    encode = _state["tokenizer"].encode_batch
    requests = iter(encode([example.request for example in kept if example.request]))
    documents, text_bytes = [], 0
    for example, story in zip(kept, encode([example.story for example in kept])):
        head = [REQUEST, *next(requests)] if example.request else []
        documents.append([*head, STORY, *story, END])
        text_bytes += len((example.request or "").encode()) + len(example.story.encode())
        _count_claims(stats, example.claims)
    lengths = list(map(len, documents))
    return np.array([token for document in documents for token in document], dtype=np.uint16), lengths, text_bytes, stats


def _count_claims(stats, claims):
    stats[claims["kind"]] += 1
    stats["with_length"] += "word_min" in claims
    stats["with_paragraphs"] += "paragraph_count" in claims


class Workers:
    """A process pool that keeps the input order and never queues more than it can soon finish."""

    def __init__(self, count, *state, start=_start):
        self.count = count
        self.pool = ProcessPoolExecutor(count, get_context("spawn"), start, state)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown(cancel_futures=True)

    def map(self, function, tasks):
        pending = deque()
        for task in tasks:
            pending.append(self.pool.submit(function, task))
            if len(pending) >= 4 * self.count:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


class Progress:
    def __init__(self, label):
        self.label, self.start, self.count, self.shown = label, time.monotonic(), 0, time.monotonic()

    def add(self, count):
        self.count += count
        if time.monotonic() - self.shown > 30:
            self.show()

    def show(self):
        self.shown = time.monotonic()
        seconds = self.shown - self.start
        print(f"{self.label}: {self.count:,} in {seconds:,.0f} s ({self.count / max(seconds, 1e-9):,.0f} per s)", flush=True)


def official_texts(path):
    """Stories of a TinyStories text file, split on its marker line."""
    pending = ""
    with path.open(encoding="utf-8", errors="replace") as stream:
        while chunk := stream.read(1 << 22):
            *finished, pending = (pending + chunk).split("<|endoftext|>")
            yield from finished
        yield pending


def parquet_rows(paths, columns):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(BATCH, columns=columns):
            yield from zip(*(batch.column(name).to_pylist() for name in columns))


def parquet_files(folder, pattern):
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise ValueError(f"No files match {folder / pattern}")
    return paths


def cleaned(workers, label, rows, stats):
    """Yield (extra columns, story, key, raw key, reason) for each source row, in order."""
    progress = Progress(label)
    rows, copies = iter(rows), deque()

    def batches():
        for batch in batched(rows, BATCH):
            copies.append([row[0] for row in batch])
            yield [row[1] for row in batch]
    for results in workers.map(_clean, batches()):
        for extra, (story, key, reason, raw_key) in zip(copies.popleft(), results, strict=True):
            stats["read"] += 1
            yield extra, story, key, raw_key, reason
        progress.add(len(results))
    progress.show()


def accept(rows, stats, seen, held_out=frozenset(), official=None, groups=frozenset()):
    """Yield (extra, key, story) for the rows that pass every check. Count the others by reason."""
    for extra, story, key, raw_key, reason in rows:
        if official is not None and raw_key not in official:
            reason = "not_in_official_file"
        elif story and key in held_out:
            reason = "validation_duplicate"
        elif groups and extra in groups:
            reason = "validation_group"
        elif not reason and key in seen:
            reason = "exact_duplicate"
        if reason:
            stats[reason] += 1
            continue
        seen.add(key)
        yield extra, key, story


def generation_group(identifier):
    group, _, member = identifier.rpartition("-")
    if not group or not member.isdecimal():
        raise ValueError("A SimpleStories row has an invalid generation_id")
    return group


def choose_summaries(paths, story_ids, passes, seed):
    """One summary per story and pass, read in a single sweep. Returns a list of string arrays, with nulls.

    Short summaries are the most like real requests. Prompt 6 is left out: it often starts "The story is about".
    """
    story_ids = np.asarray(story_ids, dtype=np.int64)
    size = int(story_ids.max(initial=-1)) + 1
    position = np.full(size, -1, dtype=np.int64)
    position[story_ids] = np.arange(len(story_ids))
    rng = np.random.default_rng([seed, 1])
    wanted = [rng.choice([0, 1, 2, 3, 4, 5, 7, 8, 9], size).astype(np.int16) * 100
              + rng.choice([8, 16, 32], size, p=[.45, .45, .10]).astype(np.int16) for _ in range(passes)]
    found = [([], []) for _ in range(passes)]
    progress = Progress("summaries")
    for path in paths:
        table = pq.read_table(path, columns=["story_id", "prompt_id", "target_tokens", "status", "summary"])
        ids = table["story_id"].to_numpy()
        code = table["prompt_id"].to_numpy().astype(np.int16) * 100 + table["target_tokens"].to_numpy().astype(np.int16)
        usable = pc.equal(table["status"], "completed").to_numpy(zero_copy_only=False) & (ids < size) & (ids >= 0)
        usable[usable] &= position[ids[usable]] >= 0
        for choice, (places, texts) in zip(wanted, found):
            rows = np.flatnonzero(usable)
            rows = rows[code[rows] == choice[ids[rows]]]
            places.append(position[ids[rows]])
            texts.append(table["summary"].take(pa.array(rows)).cast(pa.large_string()).combine_chunks())
        progress.add(len(ids))
    progress.show()
    result = []
    for places, texts in found:
        places = np.concatenate(places)
        row_of = np.full(len(story_ids), -1, dtype=np.int64)
        row_of[places] = np.arange(len(places))
        if len(np.unique(places)) != len(places):
            raise ValueError("A summary occurs twice")
        result.append(pa.concat_arrays(texts).take(pa.array(row_of, mask=row_of < 0)))
    return result


def file_record(path):
    with path.open("rb") as stream:
        return {"sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def write_rows(path, batches):
    """Pack the documents of all batches into one file, then read it back and prove that nothing is missing."""
    totals, text_bytes = Counter(), 0
    progress = Progress(path.name)

    def documents():
        nonlocal text_bytes
        for tokens, lengths, size, stats in batches:
            if sum(lengths) != len(tokens):
                raise ValueError("Document lengths do not match their tokens")
            totals.update(stats)
            totals["tokens"] += len(tokens)
            totals["token_sum"] += int(tokens.sum(dtype=np.int64))
            text_bytes += size
            yield from np.split(tokens, np.cumsum(lengths)[:-1]) if lengths else ()
            progress.add(len(lengths))
    with path.open("wb") as stream:
        for rows in batched(pack(documents()), 4096):
            stream.write(np.stack(rows).astype("<u2").tobytes())
    progress.show()

    written, targets = Counter(), 0
    rows = np.memmap(path, dtype="<u2", mode="r").reshape(-1, ROW)
    for start in range(0, len(rows), 65_536):
        part = np.asarray(rows[start:start + 65_536])
        filled = part != PAD
        if (filled[:, 1:] > filled[:, :-1]).any() or not np.isin(part[:, 0], (REQUEST, STORY)).all():
            raise ValueError(f"{path.name} has a malformed row")
        starts = np.isin(part[:, 1:], (REQUEST, STORY)) & (part[:, :-1] == END)
        written.update(documents=int((part == END).sum()), stories=int((part == STORY).sum()),
                       starts=int(starts.sum()) + len(part), requests=int((part == REQUEST).sum()),
                       tokens=int(filled.sum()), token_sum=int(part.sum(dtype=np.int64)))
        targets += int(filled[:, 1:].sum())
    count = totals["documents"]
    expected = {"documents": count, "stories": count, "starts": count, "requests": count - totals["none"],
                "tokens": totals["tokens"], "token_sum": totals["token_sum"]}
    if not count or dict(written) != expected:
        raise ValueError(f"{path.name} differs from its documents: {dict(written)} instead of {expected}")
    record = {**file_record(path), "rows": len(rows), "target_tokens": targets, "text_bytes": text_bytes}
    kinds = ("none", "plot", "character", "words", "combination")
    asked = max(count - totals["none"], 1)
    summary = {"documents": count, "dropped_by_embargo": totals["embargo"],
               "kind_shares": {kind: round(totals[kind] / count, 4) for kind in kinds},
               "length_share_of_requests": round(totals["with_length"] / asked, 4),
               "paragraph_share_of_requests": round(totals["with_paragraphs"] / asked, 4),
               "padding_share": round(1 - totals["tokens"] / rows.size, 4)}
    print(path.name, json.dumps(summary), flush=True)
    return record, summary


def build(args, staged):
    embargo = Embargo(args.embargo[0])
    counts = defaultdict(Counter)

    # 1. Validation stories, from the official validation and test splits only.
    with Workers(args.workers, None, embargo) as workers:
        def official(split):
            texts = official_texts(args.tiny / f"TinyStoriesV2-GPT4-{split}.txt")
            progress, keys = Progress(f"official {split} stories"), set()
            for batch in workers.map(_keys, batched(texts, BATCH)):
                keys.update(batch)
                progress.add(len(batch))
            progress.show()
            return keys

        def luna(split):
            return parquet_rows([args.luna / f"stories/{split}.parquet"], ["story_id", "story"])

        def simple(split):
            rows = parquet_rows(parquet_files(args.simple, f"data/{split}-*.parquet"), ["generation_id", "story"])
            return ((generation_group(identifier), story) for identifier, story in rows)

        pools, seen = {}, set()
        for source, rows, known in (("tiny", luna("validation"), official("valid")), ("simple", simple("test"), None)):
            stats = counts[f"{source}_validation"]
            rows = cleaned(workers, f"{source} validation", rows, stats)
            # The key is a hash, so this order is random and does not depend on the file order.
            pools[source] = sorted(accept(rows, stats, seen, official=known), key=lambda item: item[1])
        official_train = official("train")

    held_out, near, held_groups = [], NearMatches(), set()
    validation = {}
    summary_files = parquet_files(args.luna, "data/validation/*.parquet")
    _state["embargo"] = embargo
    for source, pool in pools.items():
        summaries = [None] * len(pool)
        if source == "tiny":
            summaries = choose_summaries(summary_files, [item[0] for item in pool], 1, args.seed)[0].to_pylist()
        stats, chosen = counts[f"{source}_validation"], []
        for (extra, key, story), summary in zip(pool, summaries, strict=True):
            item = key, story, summary
            if len(chosen) == args.validation_stories:
                stats["not_needed"] += 1
            elif source == "simple" and extra in held_groups:
                stats["validation_group"] += 1
            elif near.matches(story):
                stats["near_duplicate_of_validation"] += 1
            elif not _examples((f"{args.seed}:validation", True, [item]))[0]:
                stats["embargo"] += 1
            else:
                chosen.append(item)
                near.add(story)
                held_out.append(story)
                if source == "simple":
                    held_groups.add(extra)
        if len(chosen) < args.validation_stories:
            raise ValueError(f"Only {len(chosen)} {source} validation stories, not {args.validation_stories}")
        stats["kept"] = len(chosen)
        validation[source] = chosen
    held_keys = {key for chosen in validation.values() for key, _, _ in chosen}

    # 2. Training stories.
    seen = set()
    with Workers(args.workers, held_out, embargo) as workers:
        stats = counts["tiny_train"]
        rows = cleaned(workers, "tiny train", luna("train"), stats)
        stories = [(key, story, story_id) for story_id, key, story
                   in accept(rows, stats, seen, held_keys, official=official_train)]
        stats["kept"] = len(stories)
        del official_train
        stats = counts["simple_train"]
        rows = cleaned(workers, "simple train", simple("train"), stats)
        extra = sorted((key, story) for _, key, story in accept(rows, stats, seen, held_keys, groups=held_groups))
        stats["not_needed"] = max(len(extra) - args.simple_stories, 0)
        extra = extra[:args.simple_stories]
        stats["kept"] = len(extra)
    print(json.dumps(counts, indent=1), flush=True)

    tiny_count = len(stories)
    summaries = choose_summaries(parquet_files(args.luna, "data/train/*.parquet"), [item[2] for item in stories],
                                 args.passes, args.seed)
    stories = [item[:2] for item in stories] + extra
    missing = [int(column.null_count) for column in summaries]
    if max(missing) > .2 * tiny_count:
        raise ValueError(f"Too many stories have no summary: {missing} of {tiny_count}")

    def tasks(number, limit=None):
        """Batches of (key, story, summary) in the random order of one pass."""
        order = np.random.default_rng([args.seed, 2, number]).permutation(len(stories))[:limit]
        for start in range(0, len(order), BATCH):
            picked = order[start:start + BATCH]
            rows = pa.array(picked, mask=picked >= tiny_count)
            texts = summaries[number].take(rows).to_pylist()
            yield f"{args.seed}:{number}", False, [(*stories[i], text) for i, text in zip(picked, texts, strict=True)]

    # 3. Tokenizer, from the requests and stories of the first pass.
    with Workers(args.workers, None, embargo) as workers:
        progress = Progress("tokenizer stories")

        def texts():
            for examples in workers.map(_examples, tasks(0, args.tokenizer_stories)):
                for example in filter(None, examples):
                    if example.request:
                        yield example.request
                    yield example.story
                progress.add(len(examples))
        tokenizer = train_tokenizer(texts(), args.vocab_size)
        progress.show()
    tokenizer.save(staged / "tokenizer.json")

    # 4. Packed files.
    files, requests = {"tokenizer.json": file_record(staged / "tokenizer.json")}, {}
    _start(None, embargo, staged / "tokenizer.json")
    for source, items in validation.items():
        task = f"{args.seed}:validation", True, items
        name = f"val-{source}.bin"
        files[name], requests[name] = write_rows(staged / name, [_documents(task)])
        path = staged / f"val-{source}.jsonl"
        path.write_text("".join(json.dumps(vars(example)) + "\n" for example in _examples(task)), encoding="utf-8")
        files[path.name] = file_record(path)
    with Workers(args.workers, None, embargo, staged / "tokenizer.json") as workers:
        for number in range(args.passes):
            name = f"train-{number}.bin"
            files[name], requests[name] = write_rows(staged / name, workers.map(_documents, tasks(number)))
            if requests[name]["documents"] + requests[name]["dropped_by_embargo"] != len(stories):
                raise ValueError(f"{name} does not hold every story")
    manifest = {
        "schema": SCHEMA, "sources": SOURCES, "seed": args.seed, "passes": args.passes, "vocab_size": args.vocab_size,
        "embargo_sha256": args.embargo[1], "counts": counts, "stories_without_summary": missing, "requests": requests,
        "files": files,
    }
    (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--luna", type=Path, required=True)
    parser.add_argument("--tiny", type=Path, required=True)
    parser.add_argument("--simple", type=Path, required=True)
    parser.add_argument("--embargo", nargs=2, metavar=("FILE", "SHA256"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--simple-stories", type=int, default=370_000)
    parser.add_argument("--validation-stories", type=int, default=2_000, help="documents per source")
    parser.add_argument("--tokenizer-stories", type=int, default=300_000)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("--out already exists")
    if file_record(Path(args.embargo[0]))["sha256"] != args.embargo[1]:
        parser.error("The embargo file has another SHA-256")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".storygpt-data-", dir=args.out.parent) as temporary:
        staged = Path(temporary) / "data"
        staged.mkdir()
        build(args, staged)
        staged.rename(args.out)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
