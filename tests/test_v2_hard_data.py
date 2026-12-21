"""Hard checks of requests, name swaps and packed files. The judge reads only the request and the story."""

from collections import Counter
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest
from unittest import mock

from hypothesis import given, settings, strategies as st
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storygpt import data
from storygpt.names import FEMALE, MALE
from storygpt.requests import ADJECTIVES, KINDS, _article, build_example, swap_name
from storygpt.tokenizer import train_tokenizer

NUMBERS = {word: value for value, word in enumerate("zero one two three four five six seven eight nine ten".split())}
TIMES = {"once": 1, "twice": 2, "three times": 3}


def words_of(text):
    return re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", text)


def occurrences(term, text):
    return len(re.findall(rf"(?<![a-z0-9_]){re.escape(term.strip().lower())}(?![a-z0-9_])", " ".join(text.lower().split())))


def lies(request, story):
    """Every statement in the request that the story breaks, read from the words of the request alone."""
    found, length = [], len(words_of(story))
    for low, high in re.findall(r"(\d+)(?:-| to | and )(\d+)[ -]words?\b", request):
        found += [] if int(low) <= length <= int(high) else [f"{low}-{high} words, not {length}"]
    limits = {"about": (.9, 1.1), "around": (.9, 1.1), "roughly": (.9, 1.1), "under": (0, .999), "less than": (0, .999),
              "fewer than": (0, .999), "no more than": (0, 1), "at most": (0, 1), "up to": (0, 1), "at least": (1, 99)}
    for limit, number in re.findall(rf"\b({'|'.join(limits)}) (\d+) words", request, re.I):
        low, high = (edge * int(number) for edge in limits[limit.lower()])
        found += [] if low - 1e-6 <= length <= high + 1e-6 else [f"{limit} {number} words, not {length}"]
    paragraphs = len([part for part in re.split(r"\n\s*\n", story) if part.strip()])
    for number in re.findall(r"\b(\w+)[ -]paragraph", request):
        if paragraphs != (NUMBERS.get(number.lower()) or int(number)):
            found.append(f"{number} paragraphs, not {paragraphs}")
    listed = re.findall(r'"([^"]+)"', request)
    request = re.sub(r" in [a-z ]*\d+[^.?\n]*? words", "", request)
    for group in re.findall(r"the words? ([a-z][^\".?:\n(]*?)(?= exactly| in it| in \w+ paragraph|[.?\n(]|$)", request):
        listed += re.split(r",? and |, ", group)
    for group in re.findall(r"Words to use: ([^.]+)", request):
        listed += group.split(", ")
    found += [f"no {term!r}" for term in listed if not occurrences(term, story)]
    for term, times in re.findall(r'the (?:word|phrase) "?([^".?\n]+?)"?(?: in it)? exactly (once|twice|three times)', request):
        if occurrences(term, story) != TIMES[times]:
            found.append(f"{term!r} exactly {times}, not {occurrences(term, story)}")
    for name in re.findall(r"(?:named|called) ([A-Z]\w+)", request):
        if occurrences(name, story) < 2:
            found.append(f"no {name}")
    return found


# Each line is safe or unsafe for a swap. Either way the result must stay consistent.
TRAPS = ["Time flew by.", "The {old}s waved.", "{OLD}! RUN, {OLD}!", "It was {old}'s turn, not the {old}s' turn.",
         "He rode a {old}-shaped boat.", "{old}my laughed.", "A {low} fell down.", "Rose rose to smell a rose.",
         "Will will come in May, if he may.", '"I am {old}," said a voice.',
         "{old} Frost came in.", "An {old} doll sat there."]


class RequestTests(unittest.TestCase):
    def story(self, rng, old, traps):
        pronoun = "She" if old in FEMALE else "He"
        lines = [f"Once there was a {rng.choice(('shy', 'honest', 'old'))} {rng.choice(('owl', 'cat', 'robot'))} named {old}.",
                 *(f"{pronoun} put a {rng.choice(('red', 'ugly', 'tiny'))} {thing} under the {place}. {old} smiled."
                   for thing, place in (("kite", "bridge"), ("drum", "old table"), ("kite", "tree"), ("apple", "bed"))),
                 *(trap.format(old=old, OLD=old.upper(), low=old.lower()) for trap in traps),
                 *(f"Then {old} walked {step} steps to the quiet river and sang a song." for step in range(rng.randint(6, 10)))]
        lines.insert(5, "The kites, the drummer and the apple-cart were gone.")
        cuts = [rng.choice((" ", "\n\n")) for _ in lines]
        return "".join(line + cut for line, cut in zip(lines, cuts)).strip()

    def test_hostile_names_keep_the_story_whole_and_the_request_true(self):
        rng, swaps, requests = random.Random(0), 0, 0
        for number in range(6000):
            old = rng.choice(("Tim", "Ben", "Ann", "Sue", "Max", "Dan", "Ella", "Jack", "James", "Eve", "Leo"))
            story = self.story(rng, old, rng.sample(TRAPS, rng.choice((0, 0, 1, 2))))
            example = build_example(story, random.Random(number))
            self.assertEqual(lies(example.request or "", example.story), [], (example.request, example.story))
            requests += example.request is not None
            if example.story == story:
                continue
            swaps += 1
            before, after = re.findall(r"\w+|\W+", story), re.findall(r"\w+|\W+", example.story)
            self.assertEqual(len(before), len(after))
            changes = {(a, b) for a, b in zip(before, after) if a != b}
            new = dict(changes)[old]
            self.assertLessEqual(changes, {(old, new), (old.upper(), new.upper())})
            self.assertIn(new, FEMALE if old in FEMALE else MALE)
            self.assertNotRegex(story, rf"(?i)\b{new}")  # nobody else may already have it
            # Nothing that contains the old name may stay behind.
            self.assertNotRegex(re.sub(rf"(?i)\b(?:time|{new})\b", "", example.story), rf"(?i)\b{old}")
            self.assertNotRegex(example.request or "", rf"\b{old}\b")
        self.assertGreater(swaps, 500)
        self.assertGreater(requests, 4000)

    def test_the_judge_sees_lies(self):
        story = "Once there was a cat named Tim. Tim ran.\n\nThe cat sat on a red mat."
        for request in ("A 100-200 word story.", "A tale of about 20 words.", "Use at least 17 words.", "in 3 paragraphs",
                        'Use the word "dog".', "Use the words cat, dog and mat.", "Words to use: cat, dog.",
                        "Use the word cat exactly once.", "a cat named Tom", "under 16 words"):
            self.assertTrue(lies(request, story), request)
        self.assertEqual(lies("In two paragraphs and under 17 words, use the word cat exactly twice. It is named Tim.", story), [])

    def test_articles_follow_the_sound(self):
        an = {word for word in ADJECTIVES | KINDS if word[0] in "aeiou"} | {"honest"}
        an -= {"unicorn", "unique"}
        for word in sorted(ADJECTIVES | KINDS):
            self.assertEqual(_article(word), f"{'an' if word in an else 'a'} {word}")
        for number in range(1, 301):
            spoken_vowel = str(number)[0] == "8" or number in (11, 18)
            for phrase in (f"{number}-paragraph story", f"{number} word story", f"{number}-{number + 50} word story"):
                self.assertEqual(_article(phrase), f"{'an' if spoken_vowel else 'a'} {phrase}")


class PackedFileTests(unittest.TestCase):
    @settings(max_examples=150, deadline=None)
    @given(st.lists(st.sampled_from([2, 3, 170, 171, 172, 256, 257, 258, 510, 511, 512, 513]), min_size=1, max_size=60),
           st.sampled_from([1, 2, 5, 4096]))
    def test_awkward_lengths_lose_nothing_and_no_document_waits_forever(self, lengths, window):
        documents = [np.array([2, *[4 + i] * (n - 2), 3], dtype=np.uint16) for i, n in enumerate(lengths)]
        place = {}
        for number, row in enumerate(data.pack(documents, window)):
            self.assertEqual(len(row), 513)
            filled = row[row > 0]
            self.assertFalse(row[len(filled):].any())
            for part in np.split(filled, np.flatnonzero(filled == 3) + 1)[:-1]:
                if len(part) > 2:
                    np.testing.assert_array_equal(part, documents[part[1] - 4])
                    self.assertNotIn(int(part[1]), place)
                    place[int(part[1])] = number
            # A row starts with the oldest waiting document, so document n is out after n + 1 rows.
            self.assertTrue(all(index + 4 in place for index, n in enumerate(lengths[:number + 1]) if n > 2))
        self.assertEqual(len(place), sum(n > 2 for n in lengths))

    def test_the_file_check_notices_a_lost_a_repeated_and_a_cut_document(self):
        tokenizer = train_tokenizer(["Tim ran to the old red bridge and sang a song."] * 3, 280)
        documents = [tokenizer.document(f"Story number {i}.", "Write it." if i % 2 else None) for i in range(40)]
        batch = (np.array(sum(documents, []), dtype=np.uint16), list(map(len, documents)), 99, Counter(documents=40, none=20))
        pack = data.pack
        broken = {"lost": lambda items: pack(list(items)[1:]),
                  "repeated": lambda items: pack([*(kept := list(items)), kept[0]]),
                  "cut": lambda items: pack([item[:-2] if i == 5 else item for i, item in enumerate(items)]),
                  "changed": lambda items: pack([np.where(item == 2, 2, np.maximum(item, 9)) if i == 5 else item
                                                 for i, item in enumerate(items)])}
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            record, _ = data.write_rows(Path(folder) / "good.bin", [batch])
            self.assertEqual(record["target_tokens"], sum(map(len, documents)) - record["rows"])
            for name, change in broken.items():
                with self.subTest(name), mock.patch.object(data, "pack", change), self.assertRaises(ValueError):
                    data.write_rows(Path(folder) / f"{name}.bin", [batch])


if __name__ == "__main__":
    unittest.main()
