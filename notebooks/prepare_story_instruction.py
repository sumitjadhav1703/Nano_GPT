"""Prepare private request/story pairs from pinned English story sources."""

import argparse
from collections import Counter
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from prepare_story_corpus import CONTEXT_TARGETS, END_MARKER, PrefixMatches, common_grams, write_json
from prepare import normalize
from prepare_open import SOURCES as OPEN_SOURCES, file_sha256, identity, shingles, source_rows


INSTRUCT_REVISION = "ee050ed1f8720795be342921335e821856a2b42e"
INSTRUCT_SHA256 = {
    "train": "c2c667bc6b608509c0f02f1d5da1414a4b8810b99487fc525086ca664b6e8aa4",
    "validation": "5c54f64a9134334601336050c3f2250099d0a1a796b5ca46e14c61d2b4aee449",
}
SOURCES = {
    "tiny-instruct": {
        "dataset": "roneneldan/TinyStoriesInstruct", "revision": INSTRUCT_REVISION,
        "training": "TinyStories-Instruct-train.txt", "held_out": "TinyStories-Instruct-valid.txt",
        "paper": "https://arxiv.org/abs/2305.07759",
    },
    "simple": dict(OPEN_SOURCES["simple"], paper="https://arxiv.org/abs/2504.09184"),
}
COUNTS = {"train": dict.fromkeys(SOURCES, 10_000), "validation": dict.fromkeys(SOURCES, 250)}
DELIMITER = "<|endoftext|>"
HEADER = re.compile(r"(?mi)^[ \t]*(summary|words|features|(?:random[ \t]+)?sentence|story):[ \t]*")
RESERVED = re.compile(
    r"\b(?:summary|words|features|(?:random\s+)?sentence|story|request|assistant|user)[ \t]*:"
    r"|<\|[^>]+\|>|\[/?INST\]", re.I,
)
WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ufffd]")
SHA256 = re.compile(r"[0-9a-f]{64}")
FIRST_SENTENCE = re.compile(r'''^.*?[.!?]+[’”"]?(?=\s|$)''')
# Source stories sometimes keep the generating model's preamble or markdown.
CHATTER = re.compile(r"\A(?:sure\b[!,.]|(?:here(?:['’]s| is)|possible) [^\n]{0,60}\bstory\b)|\*\*|^---", re.I | re.M)
INCOMPLETE = re.compile(r"(?:\bto be continued|\.{3}|…)[.!?]*$", re.I)
STOP_WORDS = frozenset(("a an and as at be but by for from had has have he her him in is it its of on or she "
                        "that the their them they this to was were who will with would").split())

# Use only literal text evidence. The aliases cover common singular/plural forms
# and never turn a label into an unsupported character, action, or setting.
TOPIC_ALIASES = {
    "dinosaurs": ("dinosaur",),
    "dream worlds": ("dream world",),
    "gardens": ("garden",),
    "giant creatures": ("giant creature",),
    "hidden treasures": ("hidden treasure",),
    "magical objects": ("magical object",),
    "mysterious maps": ("mysterious map",),
    "pirates": ("pirate",),
    "riddles": ("riddle",),
    "sports": ("sport",),
    "superheroes": ("superhero",),
    "talking animals": ("talking animal",),
    "treasure hunts": ("treasure hunt",),
}


def documents(path, chunk_size=1 << 20):
    """Split on the exact sentinel, including when it crosses a read boundary."""
    pending = ""
    with path.open(encoding="utf-8") as stream:
        while chunk := stream.read(chunk_size):
            *finished, pending = (pending + chunk).split(DELIMITER)
            yield from (record for record in finished if record.strip())
        if pending.strip():
            yield pending


def instruct_fields(document):
    document = normalize(document)
    markers = list(HEADER.finditer(document))
    if not markers or document[:markers[0].start()].strip() or CONTROL.search(document):
        return {}
    fields = {}
    for index, marker in enumerate(markers):
        name = marker[1].casefold().split()[-1]
        end = markers[index + 1].start() if index + 1 < len(markers) else len(document)
        value = document[marker.end():end].strip()
        if (not value or name in fields or RESERVED.search(value)
                or ("story" in fields and (name != "summary" or index != len(markers) - 1))):
            return {}
        if name == "summary" and re.search(r"\n[ \t]*\n", value):
            return {}
        fields[name] = value
    return fields if "story" in fields else {}


def words(text):
    return WORD.findall(text.casefold().replace("’", "'"))


def normalized_story(text):
    return " ".join(words(normalize(text)))


def mentions(text, phrase):
    # The string is already tokenized. Include the apostrophe in each token by
    # using surrounding spaces, so 'cat' won't verify 'cat's'.
    return f" {phrase} " in f" {text} "


def pick(options, story_key):
    return options[int.from_bytes(story_key[:4]) % len(options)]


def tiny_request(fields, story_key, story_words):
    summary = " ".join(fields.get("summary", "").split())
    sentence = FIRST_SENTENCE.match(summary)
    if sentence and 4 <= len(words(sentence[0])) <= 36 and not CONTROL.search(summary):
        premise = sentence[0]
        overlap = (set(words(premise)) & set(story_words.split())) - STOP_WORDS
        if len(overlap) >= 2:
            template = pick(("Write a short story based on this idea: {}",
                             "Can you make up a story with this premise? {}",
                             "Tell me a story inspired by this situation: {}"), story_key)
            return template.format(premise), "summary"

    terms = []
    for term in re.split(r"[,;]", fields.get("words", "")):
        term_words = words(term)
        if len(term_words) != 1:
            continue
        word = term_words[0]
        if word not in terms and word not in STOP_WORDS and mentions(story_words, word):
            terms.append(word)
    if 2 <= len(terms) <= 3:
        quoted = [f'"{word}"' for word in terms]
        term_list = ", ".join(quoted[:-1]) + f" and {quoted[-1]}"
        return f"Make up a short story using {term_list}.", "words"

    sentence = " ".join(fields.get("sentence", "").split())
    story_text = " ".join(fields["story"].split())
    match = FIRST_SENTENCE.match(sentence)
    if (4 <= len(words(sentence)) <= 28 and match and match.end() == len(sentence)
            and re.search(r"(?<!\w)" + re.escape(sentence), story_text)):
        return f'Write a short story that includes this sentence: “{sentence}”', "sentence"
    return None, None


def simple_request(row, story_key, story_words):
    label = row.get("topic")
    if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z]+(?:[ -][A-Za-z]+){0,7}", label.strip()):
        return None, None
    topic = label.strip().lower()
    supported = next((term for term in (topic, *TOPIC_ALIASES.get(topic, ()))
                      if mentions(story_words, " ".join(words(term)))), None)
    if supported is None:
        return None, None

    theme = row.get("theme")
    if isinstance(theme, str) and re.fullmatch(r"[A-Za-z]+(?:[ -][A-Za-z]+){0,4}", theme.strip()):
        theme = theme.strip().lower()
        if theme != topic and mentions(story_words, " ".join(words(theme))):
            template = pick(("Tell me a short story about {} that touches on {}.",
                             "Write a brief story that brings together {} and {}.",
                             "Can you write a story that includes {} and {}?"), story_key)
            return template.format(topic, theme), "topic_and_theme"

    template = pick(("Tell me a short story about {}.", "Write a little story featuring {}.",
                     "Make up a story that includes {}.", "Could you tell me a tale about {}?"), story_key)
    return template.format(topic), "topic"


def story_error(story, story_words):
    if not 100 <= len(story_words.split()) <= 200:
        return "word_length"
    if (DELIMITER in story or END_MARKER.strip() in story or RESERVED.search(story)
            or CONTROL.search(story)):
        return "reserved_or_invalid_text"
    if CHATTER.search(story):
        return "generated_chatter"
    ending = story.rstrip('”’"\')]»')
    if not ending.endswith((".", "!", "?")) or INCOMPLETE.search(ending):
        return "incomplete_ending"
    return None


def verified_input(path, expected):
    if not SHA256.fullmatch(expected) or file_sha256(path) != expected:
        raise ValueError(f"Input SHA-256 mismatch: {path.name}")


def protected_stories(path):
    with path.open(encoding="utf-8") as stream:
        for line, payload in enumerate(stream, 1):
            value = json.loads(payload)
            story = value.get("story") if isinstance(value, dict) else value
            if not isinstance(story, str) or not story.strip():
                raise ValueError(f"Expected a protected story in {path.name}:{line}")
            yield story


def group_file(path):
    document = json.loads(path.read_bytes())
    if isinstance(document, dict) and set(document) == {"training", "validation"}:
        lists = list(document.values())
    else:
        lists = [document]
    if any(not isinstance(groups, list) or any(not isinstance(item, str) or not item.strip() for item in groups)
           for groups in lists):
        raise ValueError(f"Expected SimpleStories group IDs in {path.name}")
    return set(chain.from_iterable(lists))


def embargo_file(path):
    """Read only derived lexical topic/constraint metadata, including aliases."""
    document = json.loads(path.read_bytes())
    if not isinstance(document, list):
        raise ValueError("Embargo must be a JSON list of topic and constraint objects")
    keys = []
    for row in document:
        if not isinstance(row, dict) or row.keys() != {"topic", "constraint"}:
            raise ValueError("Embargo entries require only topic and constraint")
        pairs = []
        for field in ("topic", "constraint"):
            values = [row[field]] if isinstance(row[field], str) else row[field]
            if (not isinstance(values, list) or not values or any(not isinstance(value, str)
                                                                 or not words(value) for value in values)):
                raise ValueError(f"Embargo {field} must contain one or more literal phrases")
            pairs.append(tuple(" ".join(words(value)) for value in values))
        keys.append(tuple(pairs))
    return keys


def eligible(source, split, limit, rows, index, seen, groups, embargo, stats, request_types):
    for row in rows:
        stats["rows_read"] += 1
        group = None
        if source == "tiny-instruct":
            row = instruct_fields(row)
            if not row:
                stats["ambiguous_metadata"] += 1
                continue
        else:
            identifier = row.get("generation_id")
            group, _, member = identifier.rpartition("-") if isinstance(identifier, str) else ("", "", "")
            if not group or not member.isascii() or not member.isdecimal():
                raise ValueError("Pinned SimpleStories row has an invalid generation ID")
            if group in groups:
                stats["excluded_generation_group"] += 1
                continue

        story = row.get("story")
        story = normalize(story) if isinstance(story, str) else ""
        story_words = normalized_story(story)
        error = story_error(story, story_words)
        if error:
            stats[error] += 1
            continue

        key = identity(story_words)
        if key in seen:
            stats["exact_duplicate"] += 1
            continue
        make_request = tiny_request if source == "tiny-instruct" else simple_request
        request, request_type = make_request(row, key, story_words)
        if request is None:
            stats["unsupported_instruction"] += 1
            continue
        if CONTROL.search(request) or RESERVED.search(request) or END_MARKER.strip() in request:
            stats["reserved_or_invalid_instruction"] += 1
            continue
        # Match train_story.encode_record without importing the CUDA trainer.
        record = f"Request:\n{request}\nStory:\n{story}{END_MARKER}"
        if len(record.encode("utf-8")) > CONTEXT_TARGETS + 1:
            stats["unsupported_context"] += 1
            continue

        evidence = f"{normalized_story(request)} {story_words}"
        if any(any(mentions(evidence, phrase) for phrase in topics)
               and any(mentions(evidence, phrase) for phrase in constraints) for topics, constraints in embargo):
            stats["excluded_embargo"] += 1
            continue

        grams = shingles(story_words)
        prefix = index.prefix(grams)
        if index.matches(grams, prefix):
            stats["near_duplicate"] += 1
            continue

        seen.add(key)
        index.add(story_words, grams, prefix)
        if group:
            groups.add(group)
        stats["accepted"] += 1
        request_types[request_type] += 1
        if stats["accepted"] % 2_000 == 0:
            print(f"{split}/{source}: accepted {stats['accepted']:,} pairs", flush=True)
        yield {"request": request, "story": story}
        if stats["accepted"] == limit:
            return
    raise ValueError(f"{split}/{source}: only {stats['accepted']:,}/{limit:,} eligible pairs; {dict(stats)}")


def write_pairs(path, rows):
    checksum = hashlib.sha256()
    count = text_bytes = 0
    with path.open("wb") as stream:
        for row in rows:
            encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
            stream.write(encoded)
            checksum.update(encoded)
            count += 1
            text_bytes += len(row["story"].encode("utf-8"))
    return {"stories": count, "sha256": checksum.hexdigest(), "text_bytes": text_bytes}


def prepare(instruct, protected, protected_groups, embargo_input, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")
    for split, (_, digest) in instruct.items():
        if digest != INSTRUCT_SHA256[split]:
            raise ValueError(f"TinyStoriesInstruct {split} SHA-256 differs from the pinned source")
    inputs = [*instruct.values(), *protected, *protected_groups]
    if embargo_input:
        inputs.append(embargo_input)
    for path, digest in inputs:
        verified_input(path, digest)

    blocked_groups = set().union(*(group_file(path) for path, _ in protected_groups))
    embargo = embargo_file(embargo_input[0]) if embargo_input else ()
    common = common_grams(normalized_story(story) for path, _ in protected for story in protected_stories(path))
    seen, index = set(), PrefixMatches(common)
    for path, _ in protected:
        for story in protected_stories(path):
            story = normalized_story(story)
            key = identity(story)
            if key not in seen:
                seen.add(key)
                grams = shingles(story)
                index.add(story, grams, index.prefix(grams))
        print(f"Indexed {path.name}. Protected story identities: {len(seen):,}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".story-instruction-", dir=out.parent) as temp:
        staged = Path(temp) / "corpus"
        staged.mkdir()
        specs, stats, request_types, groups = {}, {}, {}, {}
        for split, purpose in (("validation", "held_out"), ("train", "training")):
            stats[split] = {source: Counter() for source in SOURCES}
            request_types[split] = {source: Counter() for source in SOURCES}
            selected_groups = set(blocked_groups)
            inputs_by_source = {"tiny-instruct": documents(instruct[split][0]),
                                "simple": source_rows("simple", purpose)}
            pairs = chain.from_iterable(
                eligible(source, split, limit, inputs_by_source[source], index, seen, selected_groups, embargo,
                         stats[split][source], request_types[split][source])
                for source, limit in COUNTS[split].items()
            )
            specs[split] = write_pairs(staged / f"{split}.jsonl", pairs)
            group_split = "training" if split == "train" else "validation"
            groups[group_split] = sorted(selected_groups - blocked_groups)
            blocked_groups.update(selected_groups)

        for path, digest in inputs:
            verified_input(path, digest)
        write_json(staged / "simple-groups.json", groups)
        write_json(staged / "manifest.json", {
            "schema": "nanogpt-story-sft-v1", "sources": SOURCES,
            "splits": specs, "source_counts": COUNTS, "exclusion_stats": stats,
            "request_type_counts": request_types, "maximum_record_bytes": CONTEXT_TARGETS + 1,
            "terminal_marker": END_MARKER, "tinystories_instruct_sha256": INSTRUCT_SHA256,
            "protected_story_files": [{"file": path.name, "sha256": digest} for path, digest in protected],
            "protected_group_files": [{"file": path.name, "sha256": digest} for path, digest in protected_groups],
            "simple_groups_sha256": file_sha256(staged / "simple-groups.json"),
            "embargo_sha256": embargo_input[1] if embargo_input else None,
            "embargo_keys": len(embargo),
        })

        lock = out.parent / f".{out.name}.publish"
        lock.mkdir()
        try:
            if out.exists() or out.is_symlink():
                raise FileExistsError(f"Output already exists: {out}")
            staged.rename(out)
        finally:
            lock.rmdir()

    print(f"Committed {specs['train']['stories']:,} train and {specs['validation']['stories']:,} validation pairs",
          flush=True)
    print(f"Manifest SHA-256 {file_sha256(out / 'manifest.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in COUNTS:
        parser.add_argument(f"--instruct-{split}", required=True, type=Path)
        parser.add_argument(f"--instruct-{split}-sha256", required=True)
    parser.add_argument("--protected", nargs=2, metavar=("FILE", "SHA256"), action="append", required=True,
                        help="Repeat for prior training/development/holdout story JSONL files")
    parser.add_argument("--protected-simple-groups", nargs=2, metavar=("FILE", "SHA256"),
                        action="append", required=True, help="Repeat for prior SimpleStories group lists")
    parser.add_argument("--embargo", nargs=2, metavar=("FILE", "SHA256"),
                        help="Optional JSON list of lexical topic and constraint pairs, with no benchmark prompts")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    instruct = {split: (getattr(args, f"instruct_{split}"), getattr(args, f"instruct_{split}_sha256"))
                for split in COUNTS}
    protected = [(Path(path), digest) for path, digest in args.protected]
    groups = [(Path(path), digest) for path, digest in args.protected_simple_groups]
    embargo = (Path(args.embargo[0]), args.embargo[1]) if args.embargo else None
    prepare(instruct, protected, groups, embargo, args.out)


if __name__ == "__main__":
    main()
