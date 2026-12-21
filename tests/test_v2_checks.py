import itertools
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "notebooks")]

import review_story_v1 as version_1
from storygpt.checks import check_story, choose, constraints_from_request, is_severely_repetitive


def story(words, start="Pip ran home."):
    return start + " " + " ".join(f"w{i}" for i in range(words - 3))


class Scoring(unittest.TestCase):
    def test_matches_the_version_1_judge(self):
        texts = ["Pip's red kite. Red  KITE!\n\nThe red-kite flew.", "", "one\n \ntwo\n\n\nthree", "a red kitesurfer",
                 story(100), story(99), story(200), story(201), "Café café\n\nred\nkite"]
        rules = [{"word_min": low, "word_max": high, "required_terms": terms, **extra}
                 for (low, high), terms, extra in itertools.product(
                     [(0, 9), (100, 200)], [[], ["red kite"], ["Pip"], ["café", "red kite"]],
                     [{}, {"paragraph_count": 2}, {"exact_term_counts": {"red kite": 2}}])]
        for text, rule in itertools.product(texts, rules):
            ours, theirs = check_story(text, rule), version_1.check_constraints(text, rule)
            self.assertEqual({key: ours[key] for key in theirs}, theirs, (text, rule))
            self.assertEqual(ours["passed"], theirs["word_budget_met"] and theirs["paragraph_count_met"]
                             and theirs["terms_met"])


class RequestParsing(unittest.TestCase):
    def test_lengths(self):
        for request, expected in {
            "Write a story about a duck.": (100, 200),
            "Write a 100-200 word story.": (100, 200), "between 120 and 180 words, please": (120, 180),
            "100 to 150 words about 3 ducks": (100, 150), "a story of about 150 words": (128, 172),
            "keep it under 150 words": (75, 150), "at least 120 words": (120, 240),
            "He found 2 coins and 30 shells.": (100, 200),
        }.items():
            parsed = constraints_from_request(request)
            self.assertEqual((parsed["word_min"], parsed["word_max"]), expected, request)

    def test_terms_names_counts_and_paragraphs(self):
        parsed = constraints_from_request(
            'In three paragraphs, tell a story about a fox named Pip. Use "red kite" exactly twice and the word ‘moon’.')
        self.assertEqual(parsed["required_terms"], ["red kite", "moon", "Pip"])
        self.assertEqual(parsed["exact_term_counts"], {"red kite": 2})
        self.assertEqual(parsed["paragraph_count"], 3)

    def test_real_wording(self):
        length = {
            "a 150-word story": (128, 172), "in 120 words please": (102, 138), "150 words max": (75, 150),
            "maximum 150 words": (75, 150), "150 words or less": (75, 150), "no longer than 150 words": (75, 150),
            "It should not be more than 180 words.": (90, 180), "Don’t go over 150 words.": (75, 150),
            "never over 150 words": (75, 150), "no less than 150 words": (150, 300), "a minimum of 120 words": (120, 240),
            "from 100 words to 150 words": (100, 150), "just under 200 words": (100, 200), "5 sentences": (100, 200), "a story of 1,000 words": (850, 1150),
        }
        for request, expected in length.items():
            parsed = constraints_from_request(request)
            self.assertEqual((parsed["word_min"], parsed["word_max"]), expected, request)
        terms = {
            "twins named Anna and Ben": ["Anna", "Ben"], "a boy named José": ["Jose"], "a robot named R2": ["R2"],
            "a story called The Lost Kite": [], 'a story called "The Lost Kite"': [], 'a story titled "Midnight"': [],
            "Her name is Lily and she is five.": ["Lily"], "the hero is named Tom's Dog": ["Tom"],
            "Use the words moon, star and sun.": ["moon", "star", "sun"], "Words to use: bridge, tiny": ["bridge", "tiny"],
            "The word count should be low.": [], 'My son said "tell me about trains".': [], "a rock 'n' roll band": [],
            "'Twas the night before the boys' race": [], "Don't forget to use \"moon\".": ["moon"],
            'Do not use "dark", but use "moon".': ["moon"],
            'Use the words "without" and "cat".': ["without", "cat"],
            'In no more than 200 words, use the word "moon".': ["moon"], 'Not over 200 words, with the word "moon".': ["moon"],
        }
        for request, expected in terms.items():
            self.assertEqual(constraints_from_request(request)["required_terms"], expected, request)
        exact = {
            "the word moon exactly twice": {"moon": 2}, 'Use "moon" twice.': {"moon": 2},
            'Use exactly two times the word "moon".': {"moon": 2}, 'Use "moon" and "sun" exactly once each.': {"moon": 1, "sun": 1},
            'Use "moon" exactly once and "sun" exactly three times.': {"moon": 1, "sun": 3}, 'Use "moon". Twice a day he sang.': {},
        }
        for request, expected in exact.items():
            self.assertEqual(constraints_from_request(request)["exact_term_counts"], expected, request)
        paragraphs = {"a single paragraph": 1, "in one short paragraph": 1, "a three-paragraph story": 3, "3-4 paragraphs": None,
                      "at least 3 paragraphs": None, "two or three paragraphs": None, "the first two paragraphs": None}
        for request, expected in paragraphs.items():
            self.assertEqual(constraints_from_request(request).get("paragraph_count"), expected, request)

    def test_forbidden_words_must_be_absent(self):
        request = 'A fox named Pip. Please avoid the word "dark".'
        self.assertEqual(choose([story(120) + " Dark!", story(120)], [True] * 2, request), (1, True))

    def test_apostrophes_are_not_quotes(self):
        for request in ("It's Tim's dog and Sue's cat.", "the dogs' bowl and the cats' bed", "don't and won't"):
            self.assertEqual(constraints_from_request(request)["required_terms"], [], request)
        self.assertEqual(constraints_from_request("use 'Tim's hat' please")["required_terms"], ["Tim's hat"])

    def test_hostile_requests_do_not_crash(self):
        for request in ("", "\"\"", "''", "exactly twice", "0 paragraphs", "(((", "\\b\"a+b(\"", "\ud83d\ude00" * 9, "99999 words"):
            check_story("A story.", constraints_from_request(request))


class Choosing(unittest.TestCase):
    def test_first_passing_attempt_wins(self):
        request = "Write a story about a fox named Pip."
        texts = [story(40), story(120, "Tom ran home."), story(120), story(130)]
        self.assertEqual(choose(texts, [True] * 4, request), (2, True))

    def test_unfinished_empty_and_looping_stories_never_pass(self):
        loop = "Pip ran home. " + "He was very happy today. " * 24
        for text, done in ((story(120), False), ("", True), (loop, True)):
            self.assertEqual(choose([text], [done], "A fox named Pip."), (0, False))

    def test_closest_attempt_when_none_pass_and_earliest_on_ties(self):
        request = 'A fox named Pip and "a blue hat".'
        self.assertEqual(choose([story(20, "Tom ran home."), story(120), story(125)], [True] * 3, request), (1, False))

    def test_repetition_rule_accepts_normal_text(self):
        self.assertFalse(is_severely_repetitive("Tim had a ball. The ball was red. Tim threw the ball. Mom saw the ball."))
        self.assertFalse(is_severely_repetitive("Hi."))
        self.assertTrue(is_severely_repetitive("She went to the park. " * 3))


if __name__ == "__main__":
    unittest.main()
