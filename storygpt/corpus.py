"""Build the version 3 pretraining corpus on a Kaggle CPU machine, streaming each source from Hugging Face.

    python -m storygpt.corpus --mix MIX.json --phase phase1 --part 0 --parts 2 --embargo FILE SHA256
        [--leaks FILE ...] [--ids FILE] [--tokenizer FILE] --out OUT

Each source is filtered, cut into sections, checked against the embargo and the test requests, tokenized and
deduplicated with MinHash. The first documents of each source are held out for validation. The sources are then
interleaved by their shares into rows and written as uint16 shards, with a manifest of counts and SHA-256 hashes.
The result does not depend on the number of workers. See FORMAT for the row layout.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from itertools import batched, islice
import json
import os
from pathlib import Path
import re
import shutil
import string
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .checks import WORD
from .data import Embargo, Progress, Workers, clean_story, file_record, pack, story_key
from .requests import plain_text
from .tokenizer import END, REQUEST, STORY, StoryTokenizer, train_tokenizer

SCHEMA = "storygpt-corpus-v3"
SECTION_WORDS = 1200  # about 1,650 tokens, so a section fits in one 2,049-token row
MIX_SCHEMA = "storygpt-mix-v1"
FORMAT = ("Rows of `row` little-endian uint16 tokens. A document is [REQUEST, *request, STORY, *text, END] for a "
          "request, [STORY, *text, END] for a story source and [*text, END] for other text. PAD (0) fills the end "
          "of a row. A document longer than a row fills whole rows first and ends in a later row. A new document "
          "starts at the start of a row and after each END.")
NEEDED = {"dataset", "revision", "license", "text"}
OPTIONAL = {"config", "split", "data_files", "where", "request", "format", "filter", "story", "dedup", "max_epochs",
            "min_words", "max_words", "unwrap"}
CAP = 19_500_000_000      # Kaggle keeps at most 20 GB of output
RESERVE = 65_536          # room left in the cap for the manifest
SHINGLE, BANDS, BAND_ROWS = 5, 14, 8  # datatrove's MinHash defaults, here over token ids
BATCH_ROWS, BATCH_BYTES = 1_000, 4 << 20

_rng = np.random.default_rng(20261224)
_SHINGLE_MIX = _rng.integers(0, 2**64, SHINGLE, dtype=np.uint64) | np.uint64(1)
_HASH_A = _rng.integers(0, 2**64, BANDS * BAND_ROWS, dtype=np.uint64) | np.uint64(1)
_HASH_B = _rng.integers(0, 2**64, BANDS * BAND_ROWS, dtype=np.uint64)
_BAND_MIX = _rng.integers(0, 2**64, BAND_ROWS, dtype=np.uint64) | np.uint64(1)
_BAND_SALT = _rng.integers(0, 2**64, BANDS, dtype=np.uint64)


# Mix files and source rows.

def check_mix(mix):
    if mix.get("schema") != MIX_SCHEMA:
        raise ValueError(f"A mix needs schema {MIX_SCHEMA}")
    for name, source in mix["sources"].items():
        if not NEEDED <= source.keys() or source.keys() - NEEDED - OPTIONAL:
            raise ValueError(f"Source {name} needs {sorted(NEEDED)} and may have {sorted(OPTIONAL)}")
    for name, phase in mix["phases"].items():
        shares = phase["shares"]
        if phase.keys() - {"tokens", "shares", "parts", "validation", "tokenizer_sample_bytes"}:
            raise ValueError(f"Phase {name} has unknown settings")
        if shares.keys() - mix["sources"].keys():
            raise ValueError(f"Phase {name} names unknown sources: {sorted(shares.keys() - mix['sources'].keys())}")
        if abs(sum(shares.values()) - 1) > 1e-6 or min(shares.values()) <= 0:
            raise ValueError(f"The shares of phase {name} must be positive and add up to 1")
    return mix


def load_mix(path):
    return check_mix(json.loads(Path(path).read_text()))


def _field(row, name):
    for part in name.split("."):
        row = row[part]
    return row


OPERATORS = {">=": lambda value, limit: value is not None and value >= limit,
             "in": lambda value, allowed: value in allowed, "not_in": lambda value, allowed: value not in allowed}


def source_rows(source, rows, id_sets):
    """Yield (request or None, text) for each row that meets the source's `where` conditions.

    A condition value "@name" is the id set of that name. `request` is a template over the row's columns.
    """
    if source.get("format") == "tinystories_instruct":
        yield from instruct_rows(rows)
        return
    tests = []
    for field, conditions in source.get("where", {}).items():
        for operator, value in conditions.items():
            if isinstance(value, str) and value.startswith("@"):
                value = id_sets[value[1:]]
            tests.append((field, OPERATORS[operator], set(value) if isinstance(value, list) else value))
    template = source.get("request")
    for row in rows:
        if all(test(_field(row, field), value) for field, test, value in tests):
            yield (template.format_map(row) if template else None), row[source["text"]]


FEATURES = {"Dialogue": "dialogue", "BadEnding": "a sad ending", "MoralValue": "a moral", "Twist": "a plot twist",
            "Foreshadowing": "foreshadowing", "Conflict": "a conflict"}


def _listed(items):
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _instruct_request(fields):
    parts = ["Write a short story."]
    if fields.get("Summary"):
        parts.append(f"It is about this: {fields['Summary']}")
    if words := [word.strip() for word in fields.get("Words", "").split(",") if word.strip()]:
        parts.append(f"Use the word{'s' * (len(words) > 1)} {_listed(words)}.")
    if features := [FEATURES.get(item.strip(), item.strip().lower()) for item in fields.get("Features", "").split(",")
                    if item.strip()]:
        parts.append(f"Include {_listed(features)}.")
    if fields.get("Random sentence"):
        parts.append(f'Include the sentence "{fields["Random sentence"]}"')
    return " ".join(parts)


def instruct_rows(rows):
    """(request, story) from the lines of TinyStoriesInstruct. Its header lines become one plain request."""
    fields, story = {}, None
    for row in rows:
        line = row["text"].strip()
        if line == "<|endoftext|>":
            if story:
                yield _instruct_request(fields), "\n\n".join(story)
            fields, story = {}, None
        elif story is not None:
            if line:
                story.append(line)
        elif line.startswith("Story:"):
            story = [line[6:].strip()] if line[6:].strip() else []
        elif ":" in line:
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    if story:
        yield _instruct_request(fields), "\n\n".join(story)


def hf_rows(source):
    """Stream a source's rows from the Hugging Face Hub at its pinned revision, with only the columns it needs."""
    from datasets import load_dataset
    dataset = load_dataset(source["dataset"], source.get("config"), split=source.get("split", "train"),
                           revision=source["revision"], data_files=source.get("data_files"), streaming=True)
    columns = {source["text"], *(field.split(".")[0] for field in source.get("where", {}))}
    columns |= {name for _, name, _, _ in string.Formatter().parse(source.get("request") or "") if name}
    return iter(dataset.select_columns(sorted(columns)))


def gutenberg_ids(catalog):
    """English text ids of the Project Gutenberg catalog (pg_catalog.csv): children's books, then other fiction."""
    children, fiction = [], []
    for row in csv.DictReader(io.StringIO(catalog)):
        if row["Type"] != "Text" or "en" not in row["Language"].split("; "):
            continue
        topics = f"{row['Subjects']} {row['Bookshelves']}".casefold()
        if re.search(r"juvenile|children|young adult|fairy tales", topics):
            children.append(row["Text#"])
        elif re.search(r"\bfiction\b|\bstories\b|\btales\b|\bnovels?\b", topics):
            fiction.append(row["Text#"])
    return {"gutenberg_children": children, "gutenberg_fiction": fiction}


# Filters and leak checks.

def clean_text(raw, unwrap=False):
    """Return (text, None), or (None, reason). A light filter for general text: the sources are filtered already."""
    if not isinstance(raw, str):
        return None, "not_text"
    text = plain_text(raw)
    if unwrap:  # hard-wrapped books: a single line break is a space
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    if "\ufffd" in text or len(text.encode()) > 1.05 * len(text):
        return None, "characters"
    return (text, None) if text else (None, "word_count")


def sections(text, max_words):
    """Cut a text at paragraph breaks into parts of at most max_words words. A longer paragraph is cut at words."""
    parts, current, size = [], [], 0
    for paragraph in filter(str.strip, re.split(r"\n{2,}", text)):
        count = len(paragraph.split())
        if current and size + count > max_words:
            parts.append("\n\n".join(current))
            current, size = [], 0
        if count > max_words:
            words = paragraph.split()
            pieces = [" ".join(words[start:start + max_words]) for start in range(0, len(words), max_words)]
            parts += pieces[:-1]
            paragraph, count = pieces[-1], len(pieces[-1].split())
        current.append(paragraph)
        size += count
    if current:
        parts.append("\n\n".join(current))
    return parts


def _stem(word):
    return re.sub(r"(?:ies|es|s|ing|ed)$", "", word)


COMMON = {_stem(word) for word in (
    "write story about words long short should must please make include children paragraphs between exactly "
    "with that this they them their there then than have from when what which where were will would could into "
    "once upon time after before each every some other also only very more most like just your been does here "
    "sentence tell tale named called").split()}


def _topic_words(text):
    """The rule of the version 2 request leak check: stemmed words of at least 4 letters, less common ones."""
    return {_stem(word) for word in re.findall(r"[a-z]{4,}", text.lower())} - COMMON


def _hashed(word):
    return hashlib.blake2b(word.encode(), digest_size=8).hexdigest()


def request_fingerprints(requests):
    """Hashed topic words of each test request, so that a job can check for leaks without the request text."""
    return [sorted({_hashed(word) for word in _topic_words(request)}) for request in requests]


class RequestLeaks:
    """A request leaks when it shares more than half of its topic words with one test request, and at least 3."""

    def __init__(self, fingerprints=()):
        self.index = defaultdict(list)
        for number, words in enumerate(fingerprints):
            for word in words:
                self.index[word].append(number)

    def hits(self, request):
        if not request:
            return False
        words = {_hashed(word) for word in _topic_words(request)}
        counts = Counter(number for word in words for number in self.index.get(word, ()))
        return any(count >= 3 and 2 * count > len(words) for count in counts.values())


def load_leaks(paths):
    """RequestLeaks over files that hold either a list of {"request"} or {"fingerprints": [...]}."""
    fingerprints, records = [], {}
    for path in map(Path, paths):
        document = json.loads(path.read_text())
        found = document["fingerprints"] if isinstance(document, dict) else request_fingerprints(
            [row["request"] for row in document])
        fingerprints += found
        records[path.name] = {**file_record(path), "requests": len(found)}
    return RequestLeaks(fingerprints), records


# MinHash deduplication.

class KeySet:
    """A set of nonzero 64-bit keys in a fixed numpy table with linear probing: 8 bytes a slot."""

    def __init__(self, slots):
        if slots < 2 or slots & (slots - 1):
            raise ValueError("The slot count must be a power of two")
        self.table = np.zeros(slots, dtype=np.uint64)
        self.mask = np.uint64(slots - 1)
        self.count = 0

    def _find(self, keys):
        """The slot of each key, or the empty slot where it would go, and whether it is there."""
        index = keys & self.mask
        while True:
            found = self.table[index]
            busy = (found != 0) & (found != keys)
            if not busy.any():
                return index, found == keys
            index[busy] = (index[busy] + np.uint64(1)) & self.mask

    def contains(self, keys):
        return self._find(np.asarray(keys, dtype=np.uint64))[1]

    def add(self, keys):
        keys = np.unique(np.asarray(keys, dtype=np.uint64))
        if (keys == 0).any():
            raise ValueError("Zero marks an empty slot")
        while keys.size:
            index, present = self._find(keys)
            keys, index = keys[~present], index[~present]
            if self.count + len(keys) > .7 * len(self.table):
                raise ValueError("The dedup table is full: give it more slots")
            free, first = np.unique(index, return_index=True)
            self.table[free] = keys[first]
            self.count += len(first)
            keys = np.delete(keys, first)  # the rest met another new key in the same slot and probe on


def _mixed(values):
    values ^= values >> np.uint64(31)
    values *= np.uint64(0x9E3779B97F4A7C15)
    return values ^ (values >> np.uint64(29))


def signature(ids):
    """MinHash values of the 5-token shingles of a text: BANDS * BAND_ROWS uint64."""
    ids = np.asarray(ids, dtype=np.uint64) + np.uint64(1)
    count = max(len(ids) - SHINGLE + 1, 1)
    with np.errstate(over="ignore"):
        shingles = np.zeros(count, dtype=np.uint64)
        for offset in range(min(SHINGLE, len(ids))):
            shingles += ids[offset:offset + count] * _SHINGLE_MIX[offset]
        return _mixed(_mixed(shingles)[:, None] * _HASH_A + _HASH_B).min(axis=0)


def band_keys(values, namespace):
    """One nonzero key per band. Documents are near copies when they share a key in the same namespace."""
    salt = np.uint64(int.from_bytes(hashlib.blake2b(namespace.encode(), digest_size=8).digest(), "big"))
    with np.errstate(over="ignore"):
        keys = (values.reshape(BANDS, BAND_ROWS) * _BAND_MIX).sum(axis=1, dtype=np.uint64) + _BAND_SALT + salt
        return _mixed(keys) | np.uint64(1)


# Work that runs in the worker processes.
_state = {}


def _start(sources, embargo, leaks, tokenizer):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _state.update(sources=sources, embargo=embargo, leaks=leaks,
                  tokenizer=tokenizer and StoryTokenizer.load(tokenizer))


def _texts(source, request, raw):
    """(was the text cut into sections, [a reason, or (request, text), for each section])"""
    story = source.get("filter") == "story"
    shortest = source.get("min_words", 50 if story else 20)
    if story:
        text, reason = clean_story(raw, (shortest, source.get("max_words", 1000)))
        parts = [text] if text else []
    else:
        text, reason = clean_text(raw, source.get("unwrap", False))
        parts = sections(text, source.get("max_words", SECTION_WORDS)) if text else []
    if reason:
        return False, [reason]
    request = request and plain_text(request)
    if request and _state["leaks"].hits(request):
        return len(parts) > 1, ["request_leak"] * len(parts)
    items = []
    for part in parts:
        if len(part.split()) < shortest:
            items.append("word_count")
        elif _state["embargo"].hits(request, part):
            items.append("embargo")
        else:
            items.append((request, part))
    return len(parts) > 1, items


def _document(source, request_ids, text_ids):
    head = [REQUEST, *request_ids, STORY] if request_ids is not None else [STORY] if source.get("story") else []
    return np.array([*head, *text_ids, END], dtype=np.uint16)


def _encode(source, pairs):
    """[(document tokens, MinHash values of the text)] for (request, text) pairs."""
    encode = _state["tokenizer"].encode_batch
    requests = iter(encode([request for request, _ in pairs if request]))
    return [(_document(source, next(requests) if request else None, ids), signature(ids))
            for (request, _), ids in zip(pairs, encode([text for _, text in pairs]), strict=True)]


def _prepare(task):
    """For each row of a batch: (row number, cut, [a reason, or (section number, tokens, MinHash values)])."""
    name, rows = task
    source = _state["sources"][name]
    checked = [(number, *_texts(source, request, text)) for number, request, text in rows]
    kept = [item for _, _, items in checked for item in items if not isinstance(item, str)]
    encoded = iter(_encode(source, kept))
    return [(number, cut, [item if isinstance(item, str) else (section, *next(encoded))
                           for section, item in enumerate(items)]) for number, cut, items in checked]


def _batches(name, rows):
    batch, size = [], 0
    for number, request, text in rows:
        batch.append((number, request, text))
        size += len(text) if isinstance(text, str) else 0
        if len(batch) >= BATCH_ROWS or size >= BATCH_BYTES:
            yield name, batch
            batch, size = [], 0
    if batch:
        yield name, batch


# The build.

def _rows_from(source, open_rows, id_sets, start=0):
    return islice(enumerate(source_rows(source, open_rows(source), id_sets)), start, None)


def _validation(name, source, open_rows, id_sets, count):
    """The first `count` distinct accepted documents, and the number of the first row left for training."""
    chosen, keys = [], set()
    for number, (request, text) in _rows_from(source, open_rows, id_sets):
        for item in _texts(source, request, text)[1]:
            if not isinstance(item, str) and (key := story_key(f"{item[0]} {item[1]}")) not in keys:
                keys.add(key)
                chosen.append(item)
        if len(chosen) >= count:
            return chosen[:count], number + 1
    raise ValueError(f"{name} gives only {len(chosen)} validation documents, not {count}")


def _sample(sources, shares, open_rows, id_sets, starts, size):
    """Texts for the tokenizer, from rows after the validation ones, about `size` bytes split by share."""
    for name, source in sources.items():
        used = 0
        for _, (request, text) in _rows_from(source, open_rows, id_sets, starts[name]):
            for item in _texts(source, request, text)[1]:
                for part in item if isinstance(item, tuple) else ():
                    if part:
                        used += len(part)
                        yield part
            if used >= shares[name] * size:
                break


def _stream(name, source, rows, workers, table, stats):
    """Accepted training documents of one source, epoch after epoch. The rows are (number, request, text)."""
    epochs = source.get("max_epochs", 1)
    accepted = set()  # (row, section) of epoch 1, which later epochs repeat
    namespace = source.get("dedup", "main")
    progress = Progress(f"{name} rows")
    for epoch in range(1, epochs + 1):
        stats["epochs"] = epoch
        for results in workers.map(_prepare, _batches(name, rows())):
            progress.add(len(results))
            for number, cut, items in results:
                stats["cut_into_sections"] += cut and epoch == 1
                for item in items:
                    if isinstance(item, str):
                        stats["dropped"][item] += epoch == 1
                        continue
                    section, tokens, values = item
                    if epoch > 1:
                        if (number, section) in accepted:
                            yield tokens
                        continue
                    keys = band_keys(values, namespace)
                    if table.contains(keys).any():
                        stats["dropped"]["near_duplicate"] += 1
                        continue
                    table.add(keys)
                    if epochs > 1:
                        accepted.add((number, section))
                    yield tokens
    progress.show()
    stats["exhausted"] = True


def _interleave(streams, budget, row):
    """Documents tagged with their source number (from 1) in the high 16 bits, each source near its budget.
    A document longer than a row comes in row-sized pieces."""
    pulled = dict.fromkeys(streams, 0)
    active = {name: iter(stream) for name, stream in streams.items() if budget[name] > 0}
    numbers = {name: number for number, name in enumerate(streams, 1)}
    while active:
        name = min(active, key=lambda item: (pulled[item] / budget[item], item))
        tokens = next(active[name], None)
        if tokens is None:
            del active[name]
            continue
        pulled[name] += len(tokens)
        if pulled[name] >= budget[name]:
            del active[name]
        tagged = tokens.astype(np.uint32) | np.uint32(numbers[name] << 16)
        yield from (tagged[start:start + row] for start in range(0, len(tagged), row))


def _write(folder, rows, row, shard_rows, max_rows, sources, name_of):
    """Write tagged rows into shards. Returns ({file: record}, tokens per source, documents per source, stopped)."""
    files, tokens, documents = {}, np.zeros(sources + 1, np.int64), np.zeros(sources + 1, np.int64)
    stream, current, written, stopped = None, {}, 0, False

    def close():
        stream.close()
        files[current.pop("name")] = {"sha256": current.pop("digest").hexdigest(), **current}
    for batch in batched(rows, 4096):
        block = np.stack(batch)
        if written + len(block) > max_rows:
            block, stopped = block[:max_rows - written], True
        while len(block):
            if stream is None:
                current = {"name": name_of(len(files)), "digest": hashlib.sha256(), "rows": 0, "tokens": 0,
                           "documents": 0}
                stream = (folder / current["name"]).open("wb")
            part, block = block[:shard_rows - current["rows"]], block[shard_rows - current["rows"]:]
            data = (part & 0xFFFF).astype("<u2")
            source = part >> 16
            filled, ends = source > 0, data == END
            tokens += np.bincount(source[filled], minlength=sources + 1)
            documents += np.bincount(source[ends], minlength=sources + 1)
            stream.write(data.tobytes())
            current["digest"].update(data.tobytes())
            current["rows"] += len(part)
            current["tokens"] += int(filled.sum())
            current["documents"] += int(ends.sum())
            written += len(part)
            if current["rows"] == shard_rows:
                close()
                stream = None
        if stopped:
            break
    if stream is not None:
        close()
    return files, tokens, documents, stopped


def build(mix, phase, out, *, embargo, leaks=(), open_rows=hf_rows, id_sets=None, tokenizer=None, part=0, parts=1,
          workers=max(1, (os.cpu_count() or 2) - 1), cap_bytes=CAP, shard_bytes=1_000_000_000, dedup_slots=1 << 29,
          allow_short=False):
    """Build one part of one phase into the new folder `out` and return its manifest."""
    mix = check_mix(mix)
    plan, row = mix["phases"][phase], mix["row"]
    setting = {key: plan.get(key, mix[key]) for key in ("validation", "tokenizer_sample_bytes")}
    total = plan["tokens"] // parts
    if total * 2 > cap_bytes - RESERVE and not allow_short:
        raise ValueError(f"{total:,} tokens do not fit the cap of {cap_bytes:,} bytes")
    sources = {name: mix["sources"][name] for name in plan["shares"]}
    budget = {name: round(share * total) for name, share in plan["shares"].items()}
    id_sets = {name: set(ids) for name, ids in (id_sets or {}).items()}
    out = Path(out)
    out.mkdir(parents=True)
    embargo_rules = Embargo(embargo)
    request_leaks, leak_records = load_leaks(leaks)
    _start(sources, embargo_rules, request_leaks, None)
    stats = {name: {key: source[key] for key in ("dataset", "config", "revision", "license") if key in source}
             | {"share": plan["shares"][name], "budget_tokens": budget[name], "tokens": 0, "documents": 0,
                "epochs": 0, "exhausted": False, "validation_documents": 0, "cut_into_sections": 0,
                "dropped": Counter()} for name, source in sources.items()}

    # 1. Validation documents: the first accepted documents of each source. Every part holds the same ones.
    validation, starts = {}, {}
    for name, source in sources.items():
        validation[name], starts[name] = _validation(name, source, open_rows, id_sets, setting["validation"])
        stats[name]["validation_documents"] = len(validation[name])

    # 2. The tokenizer: given, or trained on a sample of the mix.
    if tokenizer:
        shutil.copyfile(tokenizer, out / "tokenizer.json")
    else:
        texts = _sample(sources, plan["shares"], open_rows, id_sets, starts,
                        setting["tokenizer_sample_bytes"])
        train_tokenizer(texts, mix["vocab_size"]).save(out / "tokenizer.json")
    _state["tokenizer"] = StoryTokenizer.load(out / "tokenizer.json")
    if _state["tokenizer"].vocab_size != mix["vocab_size"]:
        raise ValueError(f"The tokenizer has {_state['tokenizer'].vocab_size} entries, not vocab_size "
                         f"{mix['vocab_size']}")

    # 3. Validation files. Their MinHash keys go in first, in every namespace, so no near copy can train.
    table, namespaces = KeySet(dedup_slots), {source.get("dedup", "main") for source in sources.values()}
    held_out, used = {}, (out / "tokenizer.json").stat().st_size
    for number, (name, source) in enumerate(sources.items(), 1):
        documents = _encode(source, validation[name])
        for _, values in documents:
            for namespace in namespaces:
                table.add(band_keys(values, namespace))
        tagged = (tokens.astype(np.uint32) | np.uint32(number << 16) for tokens, _ in documents)
        pieces = (piece[start:start + row] for piece in tagged for start in range(0, len(piece), row))
        files, *_ = _write(out, pack(pieces, row=row), row, 1 << 62, 1 << 62, len(sources),
                           lambda _, name=name: f"val-{name}.bin")
        held_out |= files
        used += sum(record["rows"] for record in files.values()) * row * 2
    max_rows = (cap_bytes - RESERVE - used) // (row * 2)
    if max_rows <= 0:
        raise ValueError("The cap leaves no room for training rows")

    # 4. Training shards: the sources interleaved by share. Rows are split between parts by number.
    with Workers(workers, sources, embargo_rules, request_leaks, str(out / "tokenizer.json"), start=_start) as pool:
        streams = {}
        for name, source in sources.items():
            def rows(source=source, start=starts[name]):
                return ((number, request, text) for number, (request, text)
                        in _rows_from(source, open_rows, id_sets, start) if (number - start) % parts == part)
            streams[name] = _stream(name, source, rows, pool, table, stats[name])
        shards, tokens, documents, stopped = _write(
            out, pack(_interleave(streams, budget, row), row=row), row, max(1, shard_bytes // (row * 2)), max_rows,
            len(sources), lambda number: f"train-{number:05d}.bin")
    for number, name in enumerate(sources, 1):
        stats[name] |= {"tokens": int(tokens[number]), "documents": int(documents[number]),
                        "dropped": dict(sorted(stats[name]["dropped"].items()))}
    rows_written = sum(record["rows"] for record in shards.values())
    manifest = {
        "schema": SCHEMA, "phase": phase, "part": part, "parts": parts, "row": row, "format": FORMAT,
        "mix_sha256": hashlib.sha256(json.dumps(mix, sort_keys=True).encode()).hexdigest(),
        "embargo_sha256": file_record(Path(embargo))["sha256"], "leak_files": leak_records,
        "id_sets": {name: len(ids) for name, ids in sorted(id_sets.items())},
        "minhash": {"shingle_tokens": SHINGLE, "bands": BANDS, "rows_per_band": BAND_ROWS, "slots": dedup_slots,
                    "keys": table.count},
        "tokenizer": {**file_record(out / "tokenizer.json"), "vocab_size": mix["vocab_size"],
                      "trained": not tokenizer},
        "planned_tokens": total, "stopped_by_cap": stopped,
        "totals": {"tokens": int(tokens.sum()), "documents": int(documents.sum()), "rows": rows_written,
                   "padding_share": round(1 - int(tokens.sum()) / max(rows_written * row, 1), 4)},
        "sources": stats, "validation": held_out, "shards": shards,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for name, record in stats.items():
        print(name, json.dumps({key: record[key] for key in ("tokens", "budget_tokens", "epochs", "exhausted")}),
              flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mix", type=Path, required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--embargo", nargs=2, metavar=("FILE", "SHA256"), required=True)
    parser.add_argument("--leaks", type=Path, nargs="*", default=[], help="test requests or their fingerprints")
    parser.add_argument("--ids", type=Path, help="JSON object of named id lists, for @name conditions")
    parser.add_argument("--tokenizer", type=Path, help="use this tokenizer instead of training one")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--cap-bytes", type=int, default=CAP)
    parser.add_argument("--shard-bytes", type=int, default=1_000_000_000)
    parser.add_argument("--dedup-slots", type=int, default=1 << 29)
    parser.add_argument("--allow-short", action="store_true", help="stop at the cap instead of refusing the plan")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("--part must be below --parts")
    if args.out.exists() or args.out.is_symlink():
        parser.error("--out already exists")
    if file_record(Path(args.embargo[0]))["sha256"] != args.embargo[1]:
        parser.error("The embargo file has another SHA-256")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".storygpt-corpus-", dir=args.out.parent) as temporary:
        staged = Path(temporary) / "corpus"
        build(load_mix(args.mix), args.phase, staged, embargo=args.embargo[0], leaks=args.leaks,
              id_sets=json.loads(args.ids.read_text()) if args.ids else None, tokenizer=args.tokenizer,
              part=args.part, parts=args.parts, workers=args.workers, cap_bytes=args.cap_bytes,
              shard_bytes=args.shard_bytes, dedup_slots=args.dedup_slots, allow_short=args.allow_short)
        staged.rename(args.out)
    print(f"Wrote {args.out}", flush=True)
    # Streaming datasets can leave threads running that keep Python from exiting; on Kaggle that cost 11 hours.
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
