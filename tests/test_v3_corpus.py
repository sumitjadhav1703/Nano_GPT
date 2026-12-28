"""Version 3 corpus builder checks, on small in-memory sources. No optimizer step and no download."""

from collections import Counter
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from storygpt.corpus import (KeySet, RequestLeaks, build, gutenberg_ids, instruct_rows, load_mix, request_fingerprints,
                             sections, source_rows)
from storygpt.data import pack
from storygpt.tokenizer import END, PAD, REQUEST, STORY, StoryTokenizer, train_tokenizer

SYLLABLES = ["ka", "lo", "mi", "ne", "ru", "ta", "vo", "si", "pe", "do", "ga", "fu", "zi", "bo", "he", "ju"]
ROW = 257


def word(rng):
    return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(1, 3)))


def text(rng, tag, number, words=50):
    """A plain story whose first two words name its source and its number."""
    body = [word(rng) for _ in range(words)]
    sentences = [" ".join(body[start:start + 8]) for start in range(0, words, 8)]
    return f"{tag} n{number} " + " ".join(sentence.capitalize() + "." for sentence in sentences)


def spec(dataset, **extra):
    return {"dataset": dataset, "revision": "0" * 40, "license": "test", "text": "text", **extra}


def mix_document(sources, shares, tokens, **extra):
    return {"schema": "storygpt-mix-v1", "row": ROW, "vocab_size": 600, "validation": 5,
            "tokenizer_sample_bytes": 150_000, "sources": sources,
            "phases": {"main": {"tokens": tokens, "shares": shares}}, **extra}


def write(folder, name, value):
    path = Path(folder) / name
    path.write_text(json.dumps(value))
    return path


def shard_documents(folder, manifest):
    """Documents of every training shard, as token lists, and the tokenizer. Rows end in padding or at a
    document's end, except the full rows that hold the first parts of a long document."""
    tokenizer = StoryTokenizer.load(folder / "tokenizer.json")
    documents = []
    for name in manifest["shards"]:
        rows = np.fromfile(folder / name, dtype="<u2").reshape(-1, manifest["row"])
        current = []
        for row in rows.tolist():
            for token in row:
                if token == PAD:
                    continue
                current.append(token)
                if token == END:
                    documents.append(current)
                    current = []
    return tokenizer, documents


def split(tokenizer, document):
    """(request or None, text) of one document."""
    if document[0] != REQUEST:
        return None, tokenizer.decode(document)
    middle = document.index(STORY)
    return tokenizer.decode(document[:middle]), tokenizer.decode(document[middle:])


def tag_of(tokenizer, document):
    return "Delta" if document[0] == REQUEST else tokenizer.decode(document).split()[0]


class Fake:
    """open_rows for in-memory sources: a fresh iterator on every call, keyed by dataset name."""

    def __init__(self, rows):
        self.rows = rows
        self.opened = Counter()

    def __call__(self, source):
        self.opened[source["dataset"]] += 1
        return iter(self.rows[source["dataset"]])


class MixTests(unittest.TestCase):
    """One build with planted problems: copies, near copies, embargoed texts and leaked requests."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        folder = Path(cls.temp.name)
        rng = random.Random(5)
        alpha = [{"text": text(rng, "Alpha", n)} for n in range(1500)]
        beta = [{"text": text(rng, "Beta", n)} for n in range(1500)]
        gamma = [{"text": text(rng, "Gamma", n), "score": n % 3} for n in range(3000)]
        cls.validation_copy = alpha[1]["text"]
        alpha[40] = {"text": cls.validation_copy}                                 # copy of a validation document
        alpha[42] = {"text": alpha[41]["text"]}                                   # exact copy
        words = alpha[44]["text"].split()
        cls.near_copy, cls.original = " ".join(words[:20] + ["zuzu"] + words[21:]), alpha[44]["text"]
        alpha[43] = {"text": cls.near_copy}                                       # near copy, found by MinHash
        cls.cross_copy = alpha[45]["text"].replace("Alpha", "Beta", 1)
        beta[50] = {"text": cls.cross_copy}                                       # copy across sources
        alpha[60] = {"text": text(rng, "Alpha", 60) + " The moon base had a green rope."}
        alpha[61] = {"text": text(rng, "Alpha", 61) + " The moon base was far."}  # half of an entry is fine
        cls.leaked = "Write a story about a lighthouse keeper who teaches a seagull to whistle."
        pairs = [{"prompt": f"Write about {word(rng)} and {word(rng)}.", "text": text(rng, "Delta", n)}
                 for n in range(800)]
        pairs[30] = {"prompt": cls.leaked.replace("Write", "Please write"), "text": text(rng, "Delta", 30)}
        pairs[31] = {"prompt": "Write anything.", "text": beta[200]["text"]}      # another namespace keeps it
        cls.embargoed_pair = text(rng, "Delta", 40) + " The moon base had a green rope."
        pairs[40] = {"prompt": "Write about the sky.", "text": cls.embargoed_pair}  # an innocent request
        pairs[41] = {"prompt": "Write about rain.", "text": alpha[2]["text"]}     # an alpha validation document
        cls.fake = Fake({"alpha": alpha, "beta": beta, "gamma": gamma, "delta": pairs})
        cls.mix = mix_document(
            {"alpha": spec("alpha", story=True), "beta": spec("beta", story=True),
             "gamma": spec("gamma", where={"score": {">=": 1}}),
             "delta": spec("delta", story=True, request="{prompt}", dedup="requests")},
            {"alpha": .4, "beta": .25, "gamma": .25, "delta": .1}, 120_000)
        cls.embargo = write(folder, "embargo.json", [{"topic": ["moon base"], "constraint": "green rope"}])
        cls.leaks = write(folder, "tests.json", [{"request": cls.leaked}])
        cls.out = folder / "out"
        cls.manifest = build(cls.mix, "main", cls.out, embargo=cls.embargo, leaks=[cls.leaks], open_rows=cls.fake,
                             workers=2, shard_bytes=ROW * 2 * 100, dedup_slots=1 << 16)
        cls.tokenizer, cls.documents = shard_documents(cls.out, cls.manifest)
        cls.requests, cls.texts = zip(*(split(cls.tokenizer, document) for document in cls.documents))

    def test_shares_are_respected_in_the_shards(self):
        tokens = Counter()
        for document in self.documents:
            tokens[tag_of(self.tokenizer, document)] += len(document)
        total = sum(tokens.values())
        self.assertGreaterEqual(total, 120_000)
        self.assertLess(total, 120_000 + 4 * ROW)
        for tag, name in (("Alpha", "alpha"), ("Beta", "beta"), ("Gamma", "gamma"), ("Delta", "delta")):
            self.assertAlmostEqual(tokens[tag] / total, self.mix["phases"]["main"]["shares"][name], delta=.003)
            self.assertEqual(self.manifest["sources"][name]["tokens"], tokens[tag])

    def test_documents_are_whole_and_marked(self):
        for document in self.documents:
            self.assertEqual(document[-1], END)
            self.assertNotIn(PAD, document)
            tag = tag_of(self.tokenizer, document)
            if tag == "Gamma":
                self.assertNotIn(STORY, document)
            elif tag == "Delta":
                self.assertEqual(document[0], REQUEST)
                self.assertEqual(document.count(STORY), 1)
            else:
                self.assertEqual(document[:1], [STORY])
        lengths = [len(document) for document in self.documents]
        self.assertEqual(sum(lengths), self.manifest["totals"]["tokens"])
        self.assertEqual(len(lengths), self.manifest["totals"]["documents"])

    def test_copies_and_near_copies_are_dropped(self):
        names = Counter(" ".join(text_.split()[:2]) for request, text_ in zip(self.requests, self.texts)
                        if request is None)
        self.assertEqual(names.most_common(1)[0][1], 1)
        self.assertNotIn("Alpha n1", names)                     # a validation document never trains
        self.assertNotIn(self.validation_copy, self.texts)
        self.assertIn(self.near_copy, self.texts)               # the near copy came first and stays
        self.assertNotIn(self.original, self.texts)
        self.assertIn("Alpha n41", names)
        self.assertNotIn(self.cross_copy, self.texts)
        self.assertIn(self.cross_copy.replace("Beta", "Alpha", 1), self.texts)
        dropped = self.manifest["sources"]["alpha"]["dropped"]
        self.assertGreaterEqual(dropped["near_duplicate"], 3)
        self.assertGreaterEqual(self.manifest["sources"]["beta"]["dropped"]["near_duplicate"], 1)

    def test_namespaces_keep_request_copies(self):
        self.assertEqual(self.requests.count("Write anything."), 1)
        story = self.texts[self.requests.index("Write anything.")]
        self.assertEqual(self.texts.count(story), 2)

    def test_embargo_and_request_leaks(self):
        self.assertFalse(any("green rope" in text_ for text_ in self.texts))
        self.assertTrue(any(text_.startswith("Alpha n61 ") for text_ in self.texts))
        self.assertEqual(self.manifest["sources"]["alpha"]["dropped"]["embargo"], 1)
        self.assertFalse(any("lighthouse" in (request or "") for request in self.requests))
        self.assertNotIn("Write about the sky.", self.requests)
        self.assertEqual(self.manifest["sources"]["delta"]["dropped"]["embargo"], 1)

    def test_validation_documents_reach_every_namespace(self):
        self.assertNotIn("Write about rain.", self.requests)
        self.assertEqual(self.manifest["sources"]["delta"]["dropped"]["near_duplicate"], 1)
        self.assertEqual(self.manifest["sources"]["delta"]["dropped"]["request_leak"], 1)

    def test_where_filter(self):
        numbers = [int(text_.split()[1][1:]) for text_ in self.texts if text_.startswith("Gamma ")]
        self.assertTrue(numbers)
        self.assertFalse([number for number in numbers if number % 3 == 0])
        self.assertTrue([number for number in numbers if number % 3 == 1])   # score 1 meets ">= 1"

    def test_validation_files(self):
        for name in ("alpha", "beta", "gamma", "delta"):
            record = self.manifest["validation"][f"val-{name}.bin"]
            self.assertEqual(record["documents"], 5)
            self.assertEqual(self.manifest["sources"][name]["validation_documents"], 5)

    def test_manifest_hashes_and_sizes(self):
        files = {**self.manifest["shards"], **self.manifest["validation"], "tokenizer.json": self.manifest["tokenizer"]}
        self.assertGreater(len(self.manifest["shards"]), 3)
        for name, record in files.items():
            data = (self.out / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), record["sha256"], name)
            if name.endswith(".bin"):
                self.assertEqual(len(data), record["rows"] * ROW * 2)
                self.assertLessEqual(len(data), ROW * 2 * 100)
        self.assertEqual(json.loads((self.out / "manifest.json").read_text()), self.manifest)
        self.assertEqual(self.manifest["tokenizer"]["vocab_size"], 600)
        self.assertFalse(self.manifest["stopped_by_cap"])
        self.assertEqual(self.manifest["mix_sha256"],
                         hashlib.sha256(json.dumps(self.mix, sort_keys=True).encode()).hexdigest())

    def test_same_bytes_with_one_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out"
            again = build(self.mix, "main", out, embargo=self.embargo, leaks=[self.leaks], open_rows=self.fake,
                          workers=1, shard_bytes=ROW * 2 * 100, dedup_slots=1 << 16)
            self.assertEqual(again["shards"], self.manifest["shards"])
            self.assertEqual(again["sources"], self.manifest["sources"])


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.embargo = write(self.folder, "embargo.json", [])

    def run_build(self, mix, name="out", **options):
        options = {"embargo": self.embargo, "leaks": [], "workers": 1, "shard_bytes": ROW * 2 * 50,
                   "dedup_slots": 1 << 16} | options
        out = self.folder / name
        return out, build(mix, "main", out, **options)

    def test_cap_stops_the_build(self):
        rng = random.Random(1)
        fake = Fake({"a": [{"text": text(rng, "Alpha", n)} for n in range(2000)]})
        mix = mix_document({"a": spec("a")}, {"a": 1.0}, 150_000)
        with self.assertRaisesRegex(ValueError, "cap"):
            self.run_build(mix, open_rows=fake, cap_bytes=230_000)
        out, manifest = self.run_build(mix, "capped", open_rows=fake, cap_bytes=230_000, allow_short=True)
        self.assertTrue(manifest["stopped_by_cap"])
        self.assertLess(manifest["totals"]["tokens"], 150_000)
        sizes = {path.name: path.stat().st_size for path in out.iterdir()}
        self.assertLessEqual(sum(sizes.values()), 230_000)
        self.assertLessEqual(sum(sizes.values()) - sizes["manifest.json"], 230_000 - 65_536)
        self.assertLessEqual(max(record["rows"] for record in manifest["shards"].values()), 50)

    def test_shares_hold_inside_the_first_shard(self):
        # Packing fills rows from a window of waiting documents, so a shard can lean towards the sources whose
        # lengths fit best within one window. A real shard holds about 1M documents against a window of 4096; here
        # a window of 8 against about 300 documents a shard gives the same proportion.
        rng = random.Random(7)
        fake = Fake({tag: [{"text": text(rng, tag, n)} for n in range(2000)] for tag in ("Alpha", "Beta", "Gamma")})
        shares = {"Alpha": .5, "Beta": .3, "Gamma": .2}
        mix = mix_document({tag: spec(tag) for tag in shares}, shares, 120_000)
        with mock.patch("storygpt.corpus.pack", partial(pack, window=8)):
            out, manifest = self.run_build(mix, open_rows=fake, shard_bytes=ROW * 2 * 100)
        self.assertGreater(len(manifest["shards"]), 4)
        tokenizer = StoryTokenizer.load(out / "tokenizer.json")
        rows = np.fromfile(out / next(iter(manifest["shards"])), dtype="<u2").reshape(-1, ROW)
        tokens, current = Counter(), []
        for token in rows.ravel().tolist():
            if token != PAD:
                current.append(token)
            if token == END:
                tokens[tag_of(tokenizer, current)] += len(current)
                current = []
        total = sum(tokens.values())
        for tag, share in shares.items():
            self.assertAlmostEqual(tokens[tag] / total, share, delta=.04, msg=tag)

    def test_repeats_stop_at_the_epoch_limit(self):
        rng = random.Random(2)
        alpha = [{"text": text(rng, "Alpha", n)} for n in range(60)]
        alpha[30] = alpha[20]                                  # dropped in the first epoch, so in every epoch
        fake = Fake({"a": alpha, "b": [{"text": text(rng, "Beta", n)} for n in range(3000)]})
        mix = mix_document({"a": spec("a", max_epochs=2), "b": spec("b")}, {"a": .5, "b": .5}, 40_000)
        out, manifest = self.run_build(mix, open_rows=fake)
        tokenizer, documents = shard_documents(out, manifest)
        names = Counter(" ".join(tokenizer.decode(document).split()[:2]) for document in documents)
        alpha = {name: count for name, count in names.items() if name.startswith("Alpha")}
        self.assertEqual(set(alpha.values()), {2})
        self.assertEqual(len(alpha), 54)                       # 60 less 5 for validation and 1 copy
        self.assertEqual(manifest["sources"]["a"]["epochs"], 2)
        self.assertTrue(manifest["sources"]["a"]["exhausted"])
        self.assertEqual(max(count for name, count in names.items() if name.startswith("Beta")), 1)

    def test_parts_are_disjoint_and_share_validation(self):
        rng = random.Random(3)
        fake = Fake({"a": [{"text": text(rng, "Alpha", n)} for n in range(1500)]})
        mix = mix_document({"a": spec("a")}, {"a": 1.0}, 20_000)
        seen, written = [], 0
        for part in range(2):
            out, manifest = self.run_build(mix, f"part{part}", open_rows=fake, part=part, parts=2)
            self.assertEqual(manifest["part"], part)
            self.assertEqual(manifest["planned_tokens"], 10_000)
            self.assertEqual(manifest["sources"]["a"]["budget_tokens"], 10_000)
            # A clean source: nothing is a near copy, so the first training row is not a validation row.
            self.assertEqual(manifest["sources"]["a"]["dropped"].get("near_duplicate", 0), 0)
            self.assertEqual(manifest["validation"]["val-a.bin"]["documents"], 5)
            written += manifest["totals"]["tokens"]
            tokenizer, documents = shard_documents(out, manifest)
            seen.append({" ".join(tokenizer.decode(document).split()[:2]) for document in documents})
            seen.append((manifest["validation"]["val-a.bin"]["sha256"], manifest["tokenizer"]["sha256"]))
        self.assertFalse(seen[0] & seen[2])
        self.assertEqual(seen[1], seen[3])
        self.assertGreater(min(len(seen[0]), len(seen[2])), 50)
        self.assertGreaterEqual(written, 20_000)
        self.assertLess(written, 20_000 + 2 * ROW)

    def test_long_documents_are_cut_into_sections_and_rows(self):
        rng = random.Random(4)
        book = "\n\n".join(text(rng, "Alpha", n, 30) for n in range(40))
        rows = [{"text": text(rng, "Alpha", n)} for n in range(100, 1100)]
        fake = Fake({"a": rows[:10] + [{"text": book}] + rows[10:]})          # after the validation rows
        mix = mix_document({"a": spec("a", max_words=200)}, {"a": 1.0}, 30_000)
        out, manifest = self.run_build(mix, open_rows=fake)
        self.assertEqual(manifest["sources"]["a"]["cut_into_sections"], 1)
        rows = np.fromfile(out / next(iter(manifest["shards"])), dtype="<u2").reshape(-1, ROW)
        self.assertTrue((rows[:, -1] != PAD).any())               # some rows are full parts of long documents

    def test_an_existing_tokenizer_is_kept(self):
        rng = random.Random(6)
        fake = Fake({"a": [{"text": text(rng, "Alpha", n)} for n in range(800)]})
        path = self.folder / "given.json"
        mix = mix_document({"a": spec("a")}, {"a": 1.0}, 10_000)
        for size in (500, 600):
            train_tokenizer([text(rng, "Alpha", n) for n in range(300)], size).save(path)
            if size == 500:
                with self.assertRaisesRegex(ValueError, "vocab"):
                    self.run_build(mix, "wrong", open_rows=fake, tokenizer=path)
        out, manifest = self.run_build(mix, open_rows=fake, tokenizer=path)
        self.assertEqual((out / "tokenizer.json").read_bytes(), path.read_bytes())
        self.assertEqual(manifest["tokenizer"]["vocab_size"], 600)


class PieceTests(unittest.TestCase):
    def test_mix_file_is_checked(self):
        good = mix_document({"a": spec("a"), "b": spec("b")}, {"a": .5, "b": .5}, 1000)
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(load_mix(write(folder, "mix.json", good)), good)
            for bad in ({**good, "phases": {"main": {"tokens": 1000, "shares": {"a": .5, "b": .4}}}},
                        {**good, "phases": {"main": {"tokens": 1000, "shares": {"a": .5, "c": .5}}}},
                        {**good, "sources": {"a": spec("a"), "b": {"dataset": "b"}}},
                        {**good, "schema": "other"}):
                with self.assertRaises(ValueError):
                    load_mix(write(folder, "mix.json", bad))

    def test_sections_fit_in_one_row(self):
        # 1,500-word sections ran past the 2,049-token row: 18% of children's book sections and 41% of fiction
        # spilled, and their ends trained without context. Gutenberg averages 1.38 tokens per word; allow 1.6.
        from storygpt.corpus import SECTION_WORDS
        mix = load_mix(ROOT / "cloud/corpus-v3-mix.json")
        self.assertLessEqual(SECTION_WORDS * 1.6 + 2, mix["row"])
        for name, source in mix["sources"].items():
            if "max_words" in source and source.get("filter") != "story":
                self.assertLessEqual(source["max_words"] * 1.6 + 2, mix["row"], name)

    def test_the_v3_mix_matches_the_plan(self):
        mix = load_mix(ROOT / "cloud/corpus-v3-mix.json")
        groups = {"general": {"fineweb_edu", "dclm_edu", "cosmo_textbooks", "wikipedia"},
                  "narrative": {"cosmo_stories", "cosmo_v2_stories", "gutenberg_children", "gutenberg_fiction",
                                "simplestories", "tinystories"},
                  "requests": {"tinystories_instruct", "cosmo_story_requests", "simplestories_requests"}}
        shares = mix["phases"]["phase1"]["shares"]
        for group, share in (("general", .525), ("narrative", .425), ("requests", .05)):
            self.assertAlmostEqual(sum(shares[name] for name in groups[group]), share, places=6)
        self.assertAlmostEqual(shares["fineweb_edu"], .325)
        self.assertEqual(mix["vocab_size"], 32768)
        self.assertEqual(mix["row"], 2049)
        anneal = mix["phases"]["phase2"]["shares"]
        for names, share in (({"simplestories", "tinystories", "cosmo_children_stories", "gutenberg_children"}, .45),
                             (groups["requests"], .15), ({"cosmo_stories", "gutenberg_fiction"}, .10),
                             ({"fineweb_edu_top", "cosmo_textbooks", "wikipedia_simple"}, .30)):
            self.assertAlmostEqual(sum(anneal[name] for name in names), share, places=6)
        for name, source in mix["sources"].items():
            self.assertRegex(source["revision"], r"\A[0-9a-f]{40}\Z", name)
            self.assertNotRegex(source["dataset"].lower(), r"writingprompts|nemotron|claude|gemini|opus|sonnet")
        proxy = mix["phases"]["proxy"]
        self.assertEqual((proxy["tokens"], proxy["parts"], proxy["shares"]), (600_000_000, 1, shares))
        self.assertNotIn("validation", proxy)   # the same 1000 held-out documents per source as phase 1
        # The ablation sets change only the narrative share; each group keeps its inner proportions.
        for name, narrative in (("abl_s45", .425), ("abl_s30", .30), ("abl_s60", .60)):
            phase = mix["phases"][name]
            self.assertEqual((phase["tokens"], phase["parts"]), (1_600_000_000, 1), name)
            self.assertAlmostEqual(sum(phase["shares"].values()), 1, places=9)
            scale = {"narrative": narrative / .425, "requests": 1, "general": (.95 - narrative) / .525}
            for group, names in groups.items():
                for source in names:
                    self.assertAlmostEqual(phase["shares"][source], shares[source] * scale[group], places=9)
        abl_anneal = mix["phases"]["abl_anneal"]
        self.assertEqual((abl_anneal["tokens"], abl_anneal["parts"], abl_anneal["shares"]), (400_000_000, 1, anneal))
        # Each phase fits under the 20 GB output cap in its parts.
        for phase in mix["phases"].values():
            self.assertLess(phase["tokens"] * 2 / phase["parts"], 19e9)

    def test_rows_of_a_source(self):
        rows = [{"text": "A", "meta": {"score": 4}, "id": "7", "topic": "cats", "style": "funny"},
                {"text": "B", "meta": {"score": 2}, "id": "8", "topic": "dogs", "style": "sad"},
                {"text": None, "meta": {"score": 5}, "id": "9", "topic": "owls", "style": "odd"}]
        source = spec("x", where={"meta.score": {">=": 3}, "id": {"in": "@kids"}},
                      request="Write a {style} story about {topic}.")
        self.assertEqual(list(source_rows(source, iter(rows), {"kids": {"7", "9"}})),
                         [("Write a funny story about cats.", "A"), ("Write a odd story about owls.", None)])
        self.assertEqual(list(source_rows(spec("x", where={"style": {"not_in": ["sad"]}}), iter(rows), {})),
                         [(None, "A"), (None, None)])

    def test_tinystories_instruct_rows(self):
        lines = ["Features: Dialogue, BadEnding", "Words: quit, oak, gloomy", "Summary: Sara wants to go home.",
                 "Story: ", "", "Sara and Ben played.", "They went home.", "<|endoftext|>",
                 "Random sentence: The sun is hot.", "Words: ride, work, upset", "Story: ", "", "Lily rode.",
                 "<|endoftext|>", "Summary: no story here", "<|endoftext|>"]
        rows = list(instruct_rows({"text": line} for line in lines))
        self.assertEqual([story for _, story in rows], ["Sara and Ben played.\n\nThey went home.", "Lily rode."])
        first, second = rows[0][0], rows[1][0]
        for part in ("Sara wants to go home.", "quit, oak and gloomy", "dialogue", "sad ending"):
            self.assertIn(part, first)
        self.assertIn('"The sun is hot."', second)
        self.assertIn("ride, work and upset", second)

    def test_sections(self):
        paragraphs = [" ".join(f"w{p}x{i}" for i in range(40)) + "." for p in range(10)]
        parts = sections("\n\n".join(paragraphs), 100)
        self.assertEqual(len(parts), 5)
        self.assertEqual(" ".join(parts).split(), "\n\n".join(paragraphs).split())
        self.assertTrue(all(len(part.split()) <= 100 for part in parts))
        long = " ".join(f"w{i}" for i in range(250))
        self.assertEqual([len(part.split()) for part in sections(long, 100)], [100, 100, 50])
        self.assertEqual(sections("short text", 100), ["short text"])

    def test_key_set(self):
        keys = KeySet(1 << 6)
        values = np.array([5, 9, 5 + 64, 9 + 128, 1 << 40], dtype=np.uint64)  # forced collisions
        self.assertFalse(keys.contains(values).any())
        keys.add(values[:3])
        self.assertEqual(keys.contains(values).tolist(), [True, True, True, False, False])
        keys.add(values)
        self.assertTrue(keys.contains(values).all())
        self.assertEqual(keys.count, 5)
        with self.assertRaisesRegex(ValueError, "full"):
            keys.add(np.arange(100, 160, dtype=np.uint64))

    def test_request_leaks(self):
        tests = ["Write a story about a lighthouse keeper who teaches a seagull to whistle.",
                 "Write a story of exactly three paragraphs about a dragon baking bread."]
        leaks = RequestLeaks(request_fingerprints(tests))
        self.assertTrue(leaks.hits("Please write about a lighthouse keeper teaching seagulls to whistle!"))
        self.assertTrue(leaks.hits("A dragon who bakes bread"))
        self.assertFalse(leaks.hits("Write a story about a dragon."))
        self.assertFalse(leaks.hits("Write a story about a seagull at sea, with a keeper of goats and a cake."))
        self.assertFalse(leaks.hits(None))
        self.assertNotIn("lighthouse", json.dumps(request_fingerprints(tests)))

    def test_gutenberg_ids(self):
        catalog = ("Text#,Type,Issued,Title,Language,Authors,Subjects,LoCC,Bookshelves\n"
                   '1,Text,2000,A,en,X,"Fairy tales; Juvenile fiction",PZ,"Children\'s Literature"\n'
                   "2,Text,2000,B,en,X,Adventure stories,PR,Category: Novels\n"
                   "3,Text,2000,C,fr,X,Juvenile fiction,PZ,\n"
                   "4,Sound,2000,D,en,X,Juvenile fiction,PZ,\n"
                   "5,Text,2000,E,en,X,United States -- History,E,Category: History\n")
        self.assertEqual(gutenberg_ids(catalog), {"gutenberg_children": ["1"], "gutenberg_fiction": ["2"]})


class WideTokenizerTests(unittest.TestCase):
    def test_a_32k_tokenizer_round_trips(self):
        rng = random.Random(0)
        vocabulary = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 11)))
                      for _ in range(30_000)]
        sample = [" ".join(rng.choice(vocabulary) for _ in range(200)) for _ in range(2_000)]
        tokenizer = train_tokenizer(sample, 32768)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            tokenizer.save(path)
            vocab = json.loads(path.read_text())["model"]["vocab"]
            self.assertEqual(sorted(vocab.values()), list(range(32768)))
            loaded = StoryTokenizer.load(path)
        for line in ("Once upon a time, Zoë met a dragon 🐉 in Kraków.", "<|story|> is plain text", sample[0],
                     "tabs\tand\nnew lines  and   spaces", "数学 and ∑ symbols"):
            ids = loaded.encode(line)
            self.assertEqual(loaded.decode(ids), line)
            self.assertTrue(all(3 < token < 32768 for token in ids))
        self.assertLess(len(loaded.encode(sample[1])), len(sample[1]) / 3)



class ExitTests(unittest.TestCase):
    def test_the_command_exits_even_if_a_library_thread_is_left_running(self):
        # On Kaggle both builds wrote their folders and then hung for 11 hours: a streaming thread kept Python alive.
        script = """
import sys, threading, time
from pathlib import Path
import storygpt.corpus as corpus
def build(mix, phase, out, **_):
    Path(out).mkdir(parents=True)
    threading.Thread(target=time.sleep, args=(600,)).start()
corpus.build, corpus.load_mix = build, lambda path: {}
sys.argv = ["corpus", "--mix", "m", "--phase", "p", "--embargo", sys.argv[1], sys.argv[2], "--out", sys.argv[3]]
corpus.main()
"""
        with tempfile.TemporaryDirectory() as folder:
            embargo = Path(folder) / "embargo.json"
            embargo.write_text("{}")
            digest = hashlib.sha256(b"{}").hexdigest()
            result = subprocess.run([sys.executable, "-c", script, str(embargo), digest, str(Path(folder) / "out")],
                                    cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Wrote", result.stdout)
            self.assertTrue((Path(folder) / "out").is_dir())


if __name__ == "__main__":
    unittest.main()
