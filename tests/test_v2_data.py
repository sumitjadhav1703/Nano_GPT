"""Version 2 data checks, up to a full build from tiny sources that the test writes itself."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest

from hypothesis import given, settings, strategies as st
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from storygpt.data import Embargo, NearMatches, ROW, clean_story, pack
from storygpt.tokenizer import END, PAD, REQUEST, STORY, StoryTokenizer
from test_v2_requests import bad_grammar, false_claims

WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
ANIMALS = "fox bear owl cat dog rabbit frog duck mouse lion turtle pony goat otter robot dragon".split()
THINGS = "kite drum lantern basket ladder ribbon bottle button candle pebble whistle marble blanket carrot".split()
PLACES = "river garden market castle forest bakery harbor library meadow station tower island school barn".split()
NAMES = {"Tim": "He", "Lily": "She", "Ben": "He", "Sue": "She", "Max": "He", "Mia": "She"}


def make_story(rng, breaks="\n"):
    """About 130 words of random but clean story."""
    name, kind = rng.choice(list(NAMES)), rng.choice(ANIMALS)
    pronoun = NAMES[name]
    lines = [f"Once upon a time, there was a {rng.choice(('shy', 'brave', 'little'))} {kind} named {name}."]
    for _ in range(11):
        thing, place, other = rng.choice(THINGS), rng.choice(PLACES), rng.choice(THINGS)
        lines.append(rng.choice((
            f"{name} carried a red {thing} to the old {place} and looked for a {other}.",
            f'"Where is my {thing}?" asked {name} near the {place}, holding a {other} tightly.',
            f"{pronoun} saw a {thing} beside the {place} and hid it under a {other}.",
            f"A {rng.choice(ANIMALS)} from the {place} wanted to trade a {thing} for a {other}.")))
    lines.append(f"{name} went home happy.")
    return "".join(line + (breaks if rng.random() < .3 else " ") for line in lines).strip()


class CleaningTests(unittest.TestCase):
    good = make_story(random.Random(1))

    def reason(self, text):
        return clean_story(text)[1]

    def test_a_good_story_is_kept(self):
        story, reason = clean_story(self.good)
        self.assertIsNone(reason)
        self.assertEqual(WORD.findall(story), WORD.findall(self.good))

    def test_punctuation_becomes_plain(self):
        story, _ = clean_story("“Oh — no…” said Tim’s\u00a0mom.  â€œYesâ€\u009d, he said.\tâ€˜Finâ€™. " + self.good)
        self.assertTrue(story.startswith('"Oh - no..." said Tim\'s mom. "Yes", he said. \'Fin\'. Once'), story[:90])

    def test_one_paragraph_break(self):
        for gap in ("\n", "\n\n", " \n \n\n", "\r\n\r\n", "\r\n"):
            story, _ = clean_story(f"It was day.{gap}{self.good}")
            self.assertTrue(story.startswith("It was day.\n\nOnce"), repr(gap))
            self.assertNotRegex(story, r"\n{3}|[^\n]\n[^\n]| \n|\n |  ")

    def test_a_line_that_goes_on_is_joined(self):
        self.assertIn('He said: "Hi."\n\nThen', clean_story(f'He said:\n"Hi."\nThen {self.good}')[0])
        self.assertIn("a big, red ball.", clean_story(f"He saw a big,\nred\nball. {self.good}")[0])

    def test_the_end_is_removed(self):
        for ending in ("\nThe End", "\n\nThe end.", " The End!", "\nTHE END.", "\n\nThe End.\n"):
            self.assertEqual(clean_story(self.good + ending), clean_story(self.good), ending)
        kept = self.good + " They walked until the end."
        self.assertTrue(clean_story(kept)[0].endswith("until the end."))

    def test_word_limits(self):
        for count, expected in ((99, "word_count"), (100, None), (200, None), (201, "word_count")):
            words = " ".join(f"{a}{b}" for a in "abcdefghijklmno" for b in "abcdefghijklmno")
            text = " ".join(words.split()[:count]).capitalize() + "."
            self.assertEqual(self.reason(text), expected, count)

    def test_dropped_for_a_reason(self):
        for text, expected in (
            (self.good[:-1], "ending"), (self.good + " And then", "ending"), (self.good + "..", "ending"),
            (self.good + " To be continued.", "chatter_or_markdown"), (self.good + " Café.", "characters"),
            (self.good + " a\x07b.", "characters"), (self.good + " 你好.", "characters"),
            (self.good + " A \ufffd.", "characters"), ("Sure! " + self.good, "chatter_or_markdown"),
            ("Here is a short story for you: " + self.good, "chatter_or_markdown"),
            (self.good + " **Bold.**", "chatter_or_markdown"), ("# Title\n\n" + self.good, "chatter_or_markdown"),
            ("---\n\n" + self.good, "chatter_or_markdown"), (self.good + " <|end|>.", "chatter_or_markdown"),
            ("Title: Fox\n" + self.good, "chatter_or_markdown"), ("The Lost Fox\n\n" + self.good, "heading"),
            ("u don't know. " + self.good, "start"), ("Tim ran to the fox. " * 22, "repetition"),
            (None, "not_text"), ("", "word_count"),
        ):
            self.assertEqual(self.reason(text), expected, repr((text or "")[:40] + " ... " + (text or "")[-30:]))

    @settings(max_examples=1000, deadline=None)
    @given(st.lists(st.one_of(st.text(max_size=8), st.sampled_from(
        ["\n", "\r\n", "“", "â€œ", "â€", "…", "The End", "\u00a0", '"', ".", " ", "<|end|>"])), max_size=12),
        st.integers(0, 50), st.booleans())
    def test_any_kept_story_is_clean(self, pieces, seed, first):
        good = make_story(random.Random(seed))
        noise = "".join(pieces)
        story, reason = clean_story(f"{noise} {good}" if first else f"{good} {noise}")
        self.assertNotEqual(story is None, reason is None)
        if story is not None:
            self.assertRegex(story, r"\A[\n\x20-\x7e]+\Z")
            self.assertTrue(100 <= len(WORD.findall(story)) <= 200)
            self.assertRegex(story, r"[.!?][\"')]*\Z")
            self.assertNotRegex(story, r"[^\n]\n[^\n]|\n{3}|  |<\|")
            self.assertEqual(clean_story(story), (story, None))


class LeakTests(unittest.TestCase):
    def test_near_matches_need_four_fifths_of_all_shingles(self):
        words = [f"w{number}" for number in range(104)]  # 100 shingles
        index = NearMatches([" ".join(words), "a b c d e f"])
        self.assertTrue(index.matches(" ".join(words)))
        self.assertTrue(index.matches(" ".join(words).upper() + "!"))
        self.assertTrue(index.matches(" ".join(words[:84])))     # 80 of 100
        self.assertFalse(index.matches(" ".join(words[:83])))    # 79 of 100
        self.assertTrue(index.matches(" ".join(words + [f"x{number}" for number in range(25)])))   # 100 of 125
        self.assertFalse(index.matches(" ".join(words + [f"x{number}" for number in range(26)])))  # 100 of 126
        self.assertFalse(index.matches("too short"))

    def test_a_copy_with_another_name_is_a_near_match(self):
        story = clean_story(make_story(random.Random(3)))[0]
        name = re.search(r"named (\w+)", story)[1]
        index = NearMatches([story])
        self.assertTrue(index.matches(re.sub(rf"\b{name}\b", "Oliver", story)))
        self.assertFalse(index.matches(clean_story(make_story(random.Random(4)))[0]))

    def test_embargo_needs_both_halves(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "embargo.json"
            path.write_text(json.dumps([{"topic": ["moon base", "lunar base"], "constraint": "green rope"},
                                        {"topic": "cat", "constraint": ["it's time"]}]))
            embargo = Embargo(path)
            for request, story, expected in (
                (None, "The Moon  Base had a green, rope.", True), ("a lunar base", "He saw a green rope.", True),
                ("a moon base", "He saw a rope.", False), (None, "A moon based green rope.", False),
                (None, "The cat said it’s time.", True), (None, "The cat's food. It's time.", False),
                ("cat", "It's time!", True), (None, "", False),
            ):
                self.assertEqual(embargo.hits(request, story), expected, (request, story))
            for bad in ({}, [{"topic": "cat"}], [{"topic": "", "constraint": "x"}], [{"topic": [], "constraint": "x"}],
                        [{"topic": "a", "constraint": "b", "note": "c"}], [{"topic": 3, "constraint": "x"}]):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    Embargo(path)


class PackingTests(unittest.TestCase):
    def pack_all(self, documents, window):
        rows = list(pack(iter(documents), window))
        self.assertTrue(all(len(row) == ROW for row in rows))
        return np.array(rows, dtype=np.uint16).reshape(-1, ROW)

    def unpack(self, rows):
        documents = []
        for row in rows.tolist():
            filled = len(row) - next((i for i, token in enumerate(reversed(row)) if token != PAD), len(row))
            self.assertGreater(filled, 0)
            start = 0
            for index in range(filled):
                self.assertNotEqual(row[index], PAD)
                if row[index] == END:
                    documents.append(row[start:index + 1])
                    start = index + 1
            self.assertEqual(start, filled)
        return documents

    def document(self, rng, size):
        head = [REQUEST, *(rng.randrange(4, 4096) for _ in range(5)), STORY] if size > 20 and rng.random() < .8 else [STORY]
        return [*head, *(rng.randrange(4, 4096) for _ in range(size - len(head) - 1)), END]

    @settings(max_examples=60, deadline=None)
    @given(st.lists(st.integers(2, ROW), max_size=150), st.integers(1, 64), st.integers(0, 9))
    def test_every_document_comes_back_whole(self, sizes, window, seed):
        rng = random.Random(seed)
        documents = [self.document(rng, size) for size in sizes]
        rows = self.pack_all([np.array(document, dtype=np.uint16) for document in documents], window)
        self.assertEqual(Counter(map(tuple, self.unpack(rows))), Counter(map(tuple, documents)))

    def test_padding_is_low_for_story_lengths(self):
        rng = random.Random(0)
        sizes = [min(400, max(125, int(rng.gauss(235, 45)))) for _ in range(20_000)]
        rows = self.pack_all([np.array([STORY, *[9] * (size - 2), END], dtype=np.uint16) for size in sizes], 4096)
        self.assertLess((rows == PAD).mean(), .05)

    def test_too_long_is_an_error(self):
        with self.assertRaises(ValueError):
            list(pack(iter([np.ones(ROW + 1, dtype=np.uint16)]), 8))


class BuildTests(unittest.TestCase):
    """One small corpus with planted problems, built twice with different worker counts."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = folder = Path(cls.temp.name)
        rng = random.Random(11)
        cls.train = [make_story(rng) for _ in range(330)]
        cls.valid = [make_story(rng) for _ in range(40)]
        cls.simple_train = [make_story(rng, "\n\n") for _ in range(120)]
        cls.simple_test = [make_story(rng, "\n\n") for _ in range(40)]

        def keep_clear(story):  # only the planted stories may meet the embargo
            return story.replace("lantern", "kite")
        cls.train = [story if index == 7 else keep_clear(story) for index, story in enumerate(cls.train)]
        cls.train[7] += " A lantern hung in the purple barn."
        cls.train[20] = cls.valid[0]                                             # exact copy of validation
        cls.train[21] = cls.valid[1].replace("went home happy", "went home very happy")  # near copy
        cls.train[22] = cls.train[23].replace("\n", "  ").upper().capitalize() + " The End"  # duplicate in training
        cls.train[23] = cls.train[23].upper().capitalize()
        cls.train[24] = "Too short."
        cls.train[25] = "**Story** " + cls.train[25]
        cls.simple_train[5] = cls.valid[2]
        groups = [f"g{index // 2}-{index % 2}" for index in range(120)]
        test_groups = [f"t{index}-0" for index in range(40)]
        groups[10:30] = [f"t{index}-1" for index in range(20)]                  # share groups with the test split

        luna, simple, tiny = folder / "luna", folder / "simple", folder / "tiny"
        for path in (luna / "stories", luna / "data/train", luna / "data/validation", simple / "data", tiny):
            path.mkdir(parents=True)
        for split, stories in (("train", cls.train), ("validation", cls.valid)):
            pq.write_table(pa.table({"split": [split] * len(stories), "story_id": range(len(stories)), "story": stories}),
                           luna / f"stories/{split}.parquet")
            rows = [{"split": split, "story_id": index, "prompt_id": prompt, "target_tokens": target,
                     "summary": cls.summary(story, prompt), "status": "error" if index % 9 == 0 else "completed"}
                    for index, story in enumerate(stories) for prompt in range(10) for target in (8, 16, 32, 64)]
            half = len(rows) // 2 + 7
            for number, part in enumerate((rows[half:], rows[:half])):  # file order must not matter
                pq.write_table(pa.Table.from_pylist(part), luna / f"data/{split}/chunk-{number}.parquet")
        pq.write_table(pa.table({"story": cls.simple_train, "topic": ["x"] * 120, "generation_id": groups}),
                       simple / "data/train-00000-of-00001.parquet")
        pq.write_table(pa.table({"story": cls.simple_test, "topic": ["x"] * 40, "generation_id": test_groups}),
                       simple / "data/test-00000-of-00001.parquet")
        official = [story for index, story in enumerate(cls.train) if index not in (30, 31)]
        (tiny / "TinyStoriesV2-GPT4-train.txt").write_text("\n<|endoftext|>\n".join(official))
        (tiny / "TinyStoriesV2-GPT4-valid.txt").write_text("\n<|endoftext|>\n".join(cls.valid))
        embargo = folder / "embargo.json"
        embargo.write_text(json.dumps([{"topic": "lantern", "constraint": ["purple barn"]}]))
        cls.embargo = embargo, hashlib.sha256(embargo.read_bytes()).hexdigest()
        cls.logs = [cls.build(f"out-{workers}", workers).stdout for workers in (1, 3)]
        cls.out = folder / "out-1"
        cls.manifest = json.loads((cls.out / "manifest.json").read_text())

    @staticmethod
    def summary(story, prompt):
        if not (named := re.search(r"(\w+) named (\w+)", story)):
            return "Nothing happens here."
        kind, name = named.groups()
        thing = re.search(rf"\b({'|'.join(THINGS)})\b", story)
        return (f"{name} the {kind} looks for a {thing[1]} near home." if thing else f"{name} the {kind} goes home.") \
            if prompt % 2 else f"The {kind} named {name} goes home happy."

    @classmethod
    def build(cls, out, workers, *extra, digest=None, check=True):
        folder = cls.folder
        return subprocess.run(
            [sys.executable, "-m", "storygpt.data", "--luna", folder / "luna", "--tiny", folder / "tiny",
             "--simple", folder / "simple", "--embargo", cls.embargo[0], digest or cls.embargo[1], "--out", folder / out,
             "--passes", "2", "--simple-stories", "60", "--validation-stories", "40", "--vocab-size", "600",
             "--workers", str(workers), *extra], cwd=ROOT, check=check, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def documents(self, name, tokenizer=None):
        rows = np.fromfile(self.out / name, dtype="<u2").reshape(-1, ROW)
        documents = PackingTests().unpack(rows)
        if tokenizer is None:
            return documents
        split = []
        for document in documents:
            at = document.index(STORY)
            self.assertEqual(document[0], REQUEST if at else STORY)
            split.append((tokenizer.decode(document[1:at]) if at else None, tokenizer.decode(document[at + 1:-1])))
        return split

    def test_folder_and_manifest(self):
        expected = {"tokenizer.json", "train-0.bin", "train-1.bin", "val-tiny.bin", "val-simple.bin", "val-tiny.jsonl",
                    "val-simple.jsonl"}
        self.assertEqual({path.name for path in self.out.iterdir()}, expected | {"manifest.json"})
        self.assertEqual(self.manifest["schema"], "storygpt-data-v1")
        self.assertEqual(set(self.manifest["files"]), expected)
        for name, record in self.manifest["files"].items():
            self.assertEqual(hashlib.sha256((self.out / name).read_bytes()).hexdigest(), record["sha256"])
        self.assertFalse([path for path in self.folder.iterdir() if path.name.startswith(".")])
        self.assertNotIn("lantern", json.dumps(self.manifest))

    def test_counts_of_tokens_and_bytes(self):
        tokenizer = StoryTokenizer.load(self.out / "tokenizer.json")
        for name in ("train-0.bin", "train-1.bin", "val-tiny.bin", "val-simple.bin"):
            record = self.manifest["files"][name]
            rows = np.fromfile(self.out / name, dtype="<u2").reshape(-1, ROW)
            self.assertEqual(record["rows"], len(rows))
            self.assertEqual(record["target_tokens"], int((rows[:, 1:] != PAD).sum()))
            texts = [text for pair in self.documents(name, tokenizer) for text in pair if text]
            self.assertEqual(record["text_bytes"], sum(len(text.encode()) for text in texts))

    def test_planted_problems_are_dropped_and_counted(self):
        counts = self.manifest["counts"]
        tiny, simple = counts["tiny_train"], counts["simple_train"]
        self.assertEqual(tiny["read"], 330)
        self.assertEqual(tiny["not_in_official_file"], 2)
        self.assertEqual(tiny["validation_duplicate"], 1)
        self.assertEqual(tiny["near_duplicate_of_validation"], 1)
        self.assertEqual(tiny["exact_duplicate"], 1)
        self.assertEqual(tiny["embargo"], 1)
        self.assertEqual(tiny["word_count"], 1)
        self.assertEqual(tiny["chatter_or_markdown"], 1)
        self.assertEqual(tiny["repetition"], 1)  # one of the random stories repeats itself
        self.assertEqual(tiny["kept"], 330 - 9)
        self.assertEqual(simple["validation_duplicate"], 1)
        self.assertEqual(simple["validation_group"], 20)
        self.assertEqual(simple["not_needed"], 120 - 1 - 20 - 60)
        for source in counts.values():
            self.assertEqual(source["read"], sum(source.values()) - source["read"])
        self.assertEqual(simple["kept"], 60)

    def test_no_validation_story_or_group_in_training(self):
        tokenizer = StoryTokenizer.load(self.out / "tokenizer.json")

        def shape(text):  # names may be swapped, so compare without capitalized words
            return " ".join(word.lower() for word in WORD.findall(text) if not word[0].isupper())
        held_out = {shape(json.loads(line)["story"]) for source in ("tiny", "simple")
                    for line in (self.out / f"val-{source}.jsonl").read_text().splitlines()}
        self.assertEqual(len(held_out), 80)
        groups = [f"g{index // 2}" for index in range(120)]
        groups[10:30] = [f"t{index}" for index in range(20)]
        test_shapes = {shape(clean_story(story)[0]): index for index, story in enumerate(self.simple_test)}
        chosen = {f"t{test_shapes[story]}" for story in held_out if story in test_shapes}
        train_groups = {shape(clean_story(story)[0]): group for story, group in zip(self.simple_train, groups)
                        if clean_story(story)[0]}
        for number in range(2):
            stories = {shape(story) for _, story in self.documents(f"train-{number}.bin", tokenizer)}
            self.assertFalse(stories & held_out)
            self.assertFalse({train_groups.get(story) for story in stories} & chosen)
            self.assertFalse([story for story in stories if "lantern" in story and "purple barn" in story])

    def test_every_pass_has_every_story_once_with_new_requests_names_and_order(self):
        tokenizer = StoryTokenizer.load(self.out / "tokenizer.json")
        first, second = (self.documents(f"train-{number}.bin", tokenizer) for number in range(2))
        kept = sum(self.manifest["counts"][source]["kept"] for source in ("tiny_train", "simple_train"))
        self.assertEqual((len(first), len(second)), (kept, kept))
        self.assertEqual([self.manifest["requests"][f"train-{n}.bin"]["documents"] for n in range(2)], [kept, kept])

        def name(story):
            return re.search(r"named ([A-Z]\w+)", story, re.I)[1]
        self.assertLess(len(set(first) & set(second)), kept // 4)
        self.assertGreater(len({name(story) for _, story in first}), 40)
        shapes = [[" ".join(word for word in WORD.findall(story) if word.islower()) for _, story in part]
                  for part in (first, second)]
        self.assertEqual(Counter(shapes[0]), Counter(shapes[1]))
        self.assertNotEqual(*shapes)

    def test_validation_files_agree_and_hold_true_claims(self):
        tokenizer = StoryTokenizer.load(self.out / "tokenizer.json")
        for source in ("tiny", "simple"):
            rows = [json.loads(line) for line in (self.out / f"val-{source}.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 40)
            self.assertTrue(all(set(row) == {"request", "story", "claims"} for row in rows))
            self.assertEqual(Counter((row["request"], row["story"]) for row in rows),
                             Counter(self.documents(f"val-{source}.bin", tokenizer)))
            for row in rows:
                example = type("Row", (), row)
                self.assertEqual(false_claims(example), [], row)
                if row["request"]:
                    self.assertEqual(bad_grammar(row["request"]), [], row["request"])

    def test_worker_count_changes_nothing(self):
        for name in (*self.manifest["files"], "manifest.json"):
            self.assertEqual((self.out / name).read_bytes(), (self.folder / "out-3" / name).read_bytes(), name)

    def test_refuses_a_wrong_embargo_and_an_existing_folder(self):
        wrong = self.build("out-bad", 1, digest="0" * 64, check=False)
        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn("SHA-256", wrong.stderr)
        existing = self.build("out-1", 1, check=False)
        self.assertNotEqual(existing.returncode, 0)
        self.assertFalse((self.folder / "out-bad").exists())

    def test_a_failed_build_leaves_nothing_behind(self):
        failed = self.build("out-fail", 1, "--validation-stories", "500", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("validation", failed.stderr)
        self.assertFalse([path for path in self.folder.iterdir() if "out-fail" in path.name or path.name.startswith(".")])


if __name__ == "__main__":
    unittest.main()
