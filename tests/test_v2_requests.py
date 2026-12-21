"""Version 2 request checks. The claim checker below is written from the rules, not from storygpt's helpers."""

from collections import Counter
import random
import re
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storygpt.names import FEMALE, MALE, UNISEX
from storygpt.requests import HELD_OUT_OPENERS, OPENERS, build_example, plain_text, swap_name

JUDGE_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")  # notebooks/review_story_v1.py
DIGITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
TIMES = {"once": 1, "twice": 2, "three times": 3}


def occurrences(term, text):
    """Count a term by scanning, with no word character allowed on either side."""
    text, term = " ".join(text.casefold().split()), " ".join(term.casefold().split())
    count = start = 0
    while (at := text.find(term, start)) >= 0:
        before, after = text[at - 1:at], text[at + len(term):at + len(term) + 1]
        if not (before.isalnum() or before == "_" or after.isalnum() or after == "_"):
            count, at = count + 1, at + len(term) - 1
        start = at + 1
    return count


def false_claims(example):
    """Every way in which the request or its claims are untrue of the story. Empty when all is well."""
    request, story, claims = example.request, example.story, example.claims
    if request is None:
        return [] if set(claims) == {"kind"} and claims["kind"] == "none" else ["claims without a request"]
    problems = []
    length = len(JUDGE_WORD.findall(story))
    paragraphs = len([part for part in re.split(r"\n[ \t]*\n", story.strip()) if part.strip()])
    known = {"kind", "frame", "summary", "character", "required_terms", "exact_term_counts", "word_min", "word_max",
             "paragraph_count"}
    if set(claims) - known:
        problems.append(f"unknown claims {set(claims) - known}")

    # What the claims say about the story.
    if "word_min" in claims and not claims["word_min"] <= length <= claims["word_max"]:
        problems.append(f"length {length} outside {claims['word_min']}-{claims['word_max']}")
    if claims.get("paragraph_count", paragraphs) != paragraphs:
        problems.append(f"{paragraphs} paragraphs, not {claims['paragraph_count']}")
    exact = claims.get("exact_term_counts", {})
    for term in claims.get("required_terms", []):
        found = occurrences(term, story)
        if not found or found != exact.get(term, found):
            problems.append(f"term {term!r} occurs {found} times")
        if term not in request:
            problems.append(f"term {term!r} is not in the request")
    if set(exact) - set(claims.get("required_terms", [])):
        problems.append("exact count without a term")
    if character := claims.get("character"):
        name = character["name"]
        if occurrences(name, story) < 2 or name not in request:
            problems.append(f"name {name!r}")
        described = [*(character.get("trait") or "").replace(",", "").split(), *(character.get("kind") or "").split()]
        near = [story[:match.start()].replace(",", "").replace(".", "").split()[-9:]
                for match in re.finditer(rf"\b{name}\b", story)]
        if described and not any(all(word in words for word in described) for words in near):
            problems.append(f"{described} is not stated beside {name}")
        if not all(occurrences(word, request) for word in described):
            problems.append(f"{described} is not in the request")
    rest = request
    if summary := claims.get("summary"):
        body = summary.rstrip(".")
        at = max(request.find(body), request.find(body[0].lower() + body[1:]))
        if at < 0:
            problems.append("summary is not in the request")
        rest = request[:at] + request[at + len(body):]
        for word in re.findall(r"(?<=[a-z,] )[A-Z][a-z]+", summary):
            if not occurrences(word, story):
                problems.append(f"summary names {word!r}")

    # What the request says, read without the claims.
    numbers = [int(number) for number in re.findall(r"\d+", rest)]
    spoken = re.findall(r"(\w+)[ -]paragraph", rest)
    if bool([n for n in numbers if n >= 50]) != ("word_min" in claims):
        problems.append("length in the request and claims differ")
    if match := re.search(r"(\d+)(?:-| to | and )(\d+)[ -]word", rest):
        if not int(match[1]) <= length <= int(match[2]):
            problems.append("range in the request is false")
    if match := re.search(r"(?:about|around|roughly|approximately) (\d+) words", rest):
        if abs(length - int(match[1])) > int(match[1]) / 10:
            problems.append("approximate length in the request is false")
    if match := re.search(r"(?:under|less than|fewer than) (\d+) words", rest):
        if not length < int(match[1]):
            problems.append("upper limit in the request is false")
    if match := re.search(r"(?:no more than|at most|up to) (\d+) words", rest):
        if not length <= int(match[1]):
            problems.append("upper limit in the request is false")
    if match := re.search(r"(?:over|more than|at least) (\d+) words", re.sub("no more than", "", rest)):
        if not length >= int(match[1]) + ("at least" not in match[0]):
            problems.append("lower limit in the request is false")
    stated = [DIGITS.get(word.lower()) or (int(word) if word.isdigit() else None) for word in spoken]
    stated += [int(number) for number in re.findall(r"Paragraphs: (\d+)", rest)]
    stated = [1 if word == "single" else n for word, n in zip(spoken + [""] * len(stated), stated)]
    if [n for n in stated if n] != ([claims["paragraph_count"]] if "paragraph_count" in claims else []):
        problems.append(f"paragraphs in the request {stated}")
    for quoted in re.findall(r'"([^"]+)"', rest):
        if quoted not in claims.get("required_terms", []):
            problems.append(f"quoted {quoted!r} is not a claim")
    if match := re.search(r"exactly (once|twice|three times)", rest):
        if [TIMES[match[1]]] != list(exact.values()):
            problems.append("exact count in the request")
    elif exact:
        problems.append("exact count is missing from the request")
    return problems


def bad_grammar(request):
    problems = []
    for article, word in re.findall(r"\b([Aa]n?) \"?([A-Za-z]+|\d+)", request):
        if word == "and":  # "the letter A and"
            continue
        vowel = bool(re.match(r"[aeiou]|8|11\b|18\b", word.lower()))
        if re.match(r"(?i)(one|once|uni(?!n)|use|usual|eu)", word):
            vowel = False
        elif re.match(r"(?i)(hour|honest|honou?r|herb|x$)", word):
            vowel = True
        if (article.lower() == "an") != vowel:
            problems.append(f"{article} {word}")
    if re.search(r"[.!?,;:]\s*[.,;:?]|\.\.| [.,;:?!]|  |\{|\}|(?:named|called|word|phrase) None\b|\( | \)", request):
        problems.append("punctuation")
    if request.count('"') % 2 or request != request.strip() or not request.isascii() or not request:
        problems.append("text form")
    return problems


def make_story(name="Tim", kind="boy", trait="little", pronoun="He", paragraphs=3):
    blocks = [f"Once upon a time, there was a {trait} {kind} named {name}. {name} lived near a small green hill. "
              f"{pronoun} had a silver key and a wooden box. Every morning {pronoun.lower()} walked under the old bridge.",
              f'One day, {name} met a wise owl. "Can you open the box?" asked the owl. {name} said, "I will try." '
              f"{pronoun} put the silver key in the lock, but it did not turn. {name} felt sad and sat on a stone.",
              f'The owl smiled. "Turn it slowly," she said. {name} turned the key again. The lid opened with a soft '
              f"click. Inside there was a golden feather. {name}'s eyes grew wide, and the owl began to laugh.",
              f"They went home together and showed the feather to everyone in the village. {name} was proud and happy."]
    return "\n\n".join(" ".join(blocks[i::paragraphs]) for i in range(paragraphs))


STORIES = [
    (make_story(), "Tim opens a wooden box with a silver key and finds a golden feather."),
    (make_story("Lily", "girl", "curious", "She", 4), "A curious girl named Lily opens a box. She finds a golden feather."),
    (make_story("Rumble", "dragon", "shy", "He", 2), "The story is about Rumble, a shy dragon who opens a wooden box."),
    (make_story("Ollie", "otter", "old", "He", 1), None),
    (make_story("Zorp", "robot", "honest", "It", 8 // 2), "Helped by an owl, Zorp opens the box."),
]


def many(count, held_out=False, seed=0):
    for index in range(count):
        story, summary = STORIES[index % len(STORIES)]
        yield build_example(story, random.Random(f"{seed}:{index}"), summary, held_out)


class SwapNameTests(unittest.TestCase):
    def test_forms_that_change(self):
        for text, expected in (
            ("Tim ran.", "Leo ran."), ("Tim's hat", "Leo's hat"), ('"TIM!" she cried.', '"LEO!" she cried.'),
            ("TIM'S HAT", "LEO'S HAT"), ("(Tim)", "(Leo)"), ("Run, Tim!", "Run, Leo!"), ("Tim\nTim", "Leo\nLeo"),
        ):
            self.assertEqual(swap_name(text, "Tim", "Leo"), expected)

    def test_forms_that_stay(self):
        for text in ("time", "Time", "Timmy", "Tims", "tim", "sentiment", "TIME", "Timber", "Tim_x", "xTim"):
            self.assertEqual(swap_name(text, "Tim", "Leo"), text)

    def test_common_words_stay(self):
        self.assertEqual(swap_name("Rose rose and picked a rose.", "Rose", "Mia"), "Mia rose and picked a rose.")

    def test_new_names_with_backslashes_are_literal(self):
        self.assertEqual(swap_name("Tim", "Tim", r"\1"), r"\1")


class NameTests(unittest.TestCase):
    def test_lists(self):
        self.assertGreaterEqual(len(FEMALE | MALE), 400)
        self.assertFalse(FEMALE & MALE or (FEMALE | MALE) & UNISEX)
        self.assertTrue(all(re.fullmatch("[A-Z][a-z]+", name) for name in FEMALE | MALE | UNISEX))
        everyday = set("Rose Hope Will May Bill Mark Joy Grace Faith Daisy Ivy Ruby Pearl Summer Autumn Dawn Frank Rich "
                       "Drew Art Gene Grant Chase Miles Penny Violet Olive Iris Holly Jasmine Ginger Amber Crystal Sky "
                       "Robin Jay Buddy Sunny Rocky Pat Rob Nick Don Dot Sandy Misty Melody Harmony Hazel Heather Poppy "
                       "Basil Reed Cliff Dale Glen Forest River Brook Star Belle Angel Paris Georgia Sydney China April "
                       "June August Eve Christian Charity Patience Honey Candy Bay Lane Dean Duke Earl King Prince".split())
        self.assertFalse((FEMALE | MALE | UNISEX) & everyday)


class SwapInStoriesTests(unittest.TestCase):
    def names(self, story, summary=None, count=200):
        examples = [build_example(story, random.Random(seed), summary) for seed in range(count)]
        return examples, Counter(re.search(r"named (\w+)", example.story)[1] for example in examples)

    def test_about_half_are_swapped_to_the_same_gender(self):
        for name, pronoun, pool in (("Tim", "He", MALE), ("Lily", "She", FEMALE)):
            _, names = self.names(make_story(name, "child", "kind", pronoun))
            self.assertTrue(80 <= names[name] <= 120, names[name])
            self.assertLessEqual(set(names), pool)
            self.assertGreater(len(names), 70)

    def test_swap_reaches_story_summary_and_claims(self):
        examples, _ = self.names(*STORIES[0])
        for example in examples:
            name = re.search(r"named (\w+)", example.story)[1]
            self.assertEqual(example.story, make_story().replace("Tim", name))
            if name != "Tim":
                self.assertNotRegex(f"{example.request} {example.claims}", r"\bTim\b")

    def test_no_swap_when_unsure(self):
        base = make_story()
        unsure = {
            "opposite pronouns": make_story("Tim", pronoun="She"),
            "unisex name, mixed pronouns": make_story("Sam"),  # the owl is "she"
            "nickname": base.replace("The owl smiled.", "The owl smiled at Timmy."),
            "also a lower-case word": base.replace("a soft click", "a soft tim"),
            "part of a hyphenated word": base.replace("The owl smiled.", "The owl smiled at Tim-Tim."),
            "surname": base.replace("The owl smiled.", "The owl smiled at Tim Frost."),
            "spelled out": base.replace("The owl smiled.", "The owl wrote T-I-M."),
            "a letter": base.replace("The owl smiled.", "The owl drew a T."),
            "everyday word": make_story("Rose", "girl", pronoun="She"),
            "everyday word Will": make_story("Will"),
        }
        for reason, story in unsure.items():
            examples, names = self.names(story, count=60)
            self.assertEqual(len(names), 1, reason)
            self.assertTrue(all(example.story == story for example in examples), reason)

    def test_a_new_name_is_never_already_there(self):
        others = " ".join(f"{name} waved." for name in sorted(MALE - {"Zeke"}) if not name.startswith("Tim"))
        story = make_story() + "\n\n" + others
        _, names = self.names(story, count=40)
        self.assertLessEqual(set(names), {"Tim", "Timmy", "Timothy", "Zeke"})
        self.assertGreater(len(set(names)), 1, "No name was swapped, so this proved nothing")


class RequestTests(unittest.TestCase):
    def test_every_claim_is_true(self):
        for held_out in (False, True):
            for example in many(4000, held_out):
                self.assertEqual(false_claims(example), [], (example.request, example.claims))

    def test_the_checker_catches_lies(self):
        story = make_story()
        base = {"kind": "words", "required_terms": ["owl"]}
        lies = [
            ("Write a story that uses the word \"tiger\".", {"kind": "words", "required_terms": ["tiger"]}),
            ('Use the word "owl" exactly twice.', base | {"exact_term_counts": {"owl": 2}}),
            ('Use the word "owl". Make it 150-160 words.', base | {"word_min": 150, "word_max": 160}),
            ('Use the word "owl" in 4 paragraphs.', base | {"paragraph_count": 4}),
            ('Use the word "owl" in 3 paragraphs.', base),
            ("A story about a shy boy named Tim.", {"kind": "character", "character": {"name": "Tim", "kind": "boy", "trait": "shy"}}),
            ("Plot: Tim meets Anna.", {"kind": "plot", "summary": "Tim meets Anna."}),
        ]
        example = build_example(story, random.Random(0))
        for request, claims in lies:
            self.assertTrue(false_claims(type(example)(request, story, claims)), request)

    def test_requests_read_as_clean_sentences(self):
        for example in many(6000):
            if example.request is not None:
                self.assertEqual(bad_grammar(example.request), [], example.request)
                if name := example.claims.get("character", {}).get("name"):
                    self.assertNotIn(name.lower(), example.request.split())

    def test_kinds_are_near_their_targets(self):
        # The weights are tuned on real data, where a quarter of the stories introduce no character.
        kinds = Counter(example.claims["kind"] for example in many(6000))
        total = kinds.total()
        for kind, target in (("none", .20), ("plot", .35), ("character", .20), ("words", .10), ("combination", .15)):
            self.assertAlmostEqual(kinds[kind] / total, target, delta=.10, msg=f"{kind} {kinds}")

    def test_extras_are_near_their_targets(self):
        claims = [example.claims for example in many(6000) if example.request]
        stated = [(c["word_min"], c["word_max"]) for c in claims if "word_min" in c]
        self.assertAlmostEqual(len(stated) / len(claims), .5, delta=.04)
        self.assertEqual(Counter(stated).most_common(1)[0][0], (100, 200))
        self.assertAlmostEqual(sum("paragraph_count" in c for c in claims) / len(claims), .10, delta=.03)

    def test_combinations_hold_two_or_three_parts(self):
        for example in many(3000):
            parts = sum(part in example.claims for part in ("summary", "character", "required_terms"))
            self.assertIn(parts, {"none": (0,), "combination": (2, 3)}.get(example.claims["kind"], (1,)))

    def test_frames_are_many_and_the_reserved_ones_stay_out_of_training(self):
        def starts(request, openers):
            return any(opener and opener.strip().lower() in request.lower() for opener, _ in openers)
        self.assertFalse(set(OPENERS) & set(HELD_OUT_OPENERS))
        self.assertAlmostEqual(len(HELD_OUT_OPENERS) / len(OPENERS + HELD_OUT_OPENERS), .10, delta=.04)
        frames = {}
        for held_out in (False, True):
            examples = [example for example in many(4000, held_out) if example.request]
            frames[held_out] = {example.claims["frame"] for example in examples}
            self.assertEqual({starts(example.request, HELD_OUT_OPENERS) for example in examples}, {held_out})
        self.assertGreaterEqual(len(frames[False]), 200)
        self.assertFalse(frames[False] & frames[True])

    def test_a_summary_that_names_a_stranger_is_not_used(self):
        for seed in range(100):
            example = build_example(make_story(), random.Random(seed), "Tim and Anna open a box with a silver key.")
            self.assertNotIn("summary", example.claims)
            self.assertNotIn("Anna", example.request or "")

    def test_an_unusable_summary_is_not_used(self):
        for summary in ("", "   ", "Tim", "Tim finds a", "**Tim** opens a box with a key.", "Tim opens 箱 with a key.",
                        "The main character is Tim.", "Pirates sail across oceans hunting whales.",
                        'Tim opens the wooden box after a "rescue" with a silver key.'):
            for seed in range(60):
                self.assertNotIn("summary", build_example(make_story(), random.Random(seed), summary).claims, summary)

    def test_a_trait_needs_the_story(self):
        story = make_story().replace("a little boy named Tim", "a boy named Tim")
        for seed in range(200):
            character = build_example(story, random.Random(seed)).claims.get("character", {})
            self.assertIsNone(character.get("trait"))

    def test_descriptions_that_belong_to_someone_else(self):
        tail = make_story().replace("there was a little boy named Tim. ", "they met. ")
        for opening in ("There was a cat and a dog named Tim and Spot.", "There was a girl with a dog. Her name was Tim.",
                        "There was a place called Tim.", "He was in a group of boys named Tim."):
            for seed in range(80):
                character = build_example(f"{opening} {tail}", random.Random(seed)).claims.get("character", {})
                self.assertIsNone(character.get("kind"), opening)

    def test_stories_with_nothing_to_ask_for(self):
        story = "It was. " * 60
        for seed in range(50):
            example = build_example(story, random.Random(seed))
            self.assertIsNone(example.request)
            self.assertEqual(example.story, story)

    def test_words_glued_to_digits_are_not_claimed(self):
        story = "It was. " * 40 + "He had a kite2 and a 3lantern. " * 10
        for seed in range(80):
            self.assertEqual(false_claims(build_example(story, random.Random(seed))), [])

    def test_same_seed_same_example(self):
        self.assertEqual(list(many(300, seed=4)), list(many(300, seed=4)))
        self.assertNotEqual(list(many(300, seed=4)), list(many(300, seed=5)))

    def test_plain_text(self):
        self.assertEqual(plain_text("“Hi” — it’s…\u00a0fine â€œyesâ€\u009d Itâ€™s \x93ok\x94"),
                         '"Hi" - it\'s... fine "yes" It\'s "ok"')


if __name__ == "__main__":
    unittest.main()
