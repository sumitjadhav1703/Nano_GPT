"""Checks on what the stronger model writes, before any of it can become training data."""

from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storygpt.checks import check_story, constraints_from_request
from storygpt.teach import (ASKS, VOICES, false_names, finish, make_spec, parse_read, parse_write, read_prompt,
                            write_prompt)

STORY = ("Mia had a red kite. She took the kite to the hill behind her house, because the wind was strong there. "
         "The kite went up and up, and Mia laughed.\n\nThen the string broke. The red kite flew over the trees and "
         "was gone. Mia looked in the bushes and behind the shed, but she did not see it. She sat down and felt sad.\n\n"
         "A small bird came to the fence and began to sing. Mia followed the bird to the old oak tree. The kite was "
         "on a low branch, and its tail moved in the wind. Mia climbed on a stone and pulled the kite down.\n\n"
         "She thanked the bird and gave it some bread. Then she tied a new string to her kite and ran home to show "
         "her dad what she had found.")
EVENTS = "EVENTS:\n- Mia flies her red kite\n- The string breaks\n2. A bird leads Mia to a tree\n- Mia gets the kite back.\n"
SPEC = {"terms": ["oak tree"], "name": "Mia", "paragraphs": 4, "who": "a girl named Mia", "voice": VOICES[0]}


class ParseTests(unittest.TestCase):
    def test_reads_events_and_requests(self):
        events, requests = parse_read(EVENTS + "REQUEST 1: Tell me about a lost kite\nREQUEST 2: \"A story where a "
                                               "bird helps a girl\"\nREQUEST 3: Write this in 100 words about a kite")
        self.assertEqual(events, ["Mia flies her red kite", "The string breaks", "A bird leads Mia to a tree",
                                  "Mia gets the kite back"])
        self.assertEqual(requests, ["Tell me about a lost kite", "A story where a bird helps a girl", None])

    def test_refuses_answers_in_another_form(self):
        good = EVENTS + "REQUEST 1: One small kite\nREQUEST 2: One lost kite\nREQUEST 3: One red kite"
        self.assertTrue(parse_read(good))
        for bad in (good.replace("REQUEST 2", "Request two"), good.replace("EVENTS:", "Sure! EVENTS:"),
                    "EVENTS:\n- One\nREQUEST 1: a b c\nREQUEST 2: a b c\nREQUEST 3: a b c", ""):
            with self.subTest(bad[:20]):
                self.assertIsNone(parse_read(bad))

    def test_a_written_story_must_be_clean_and_keep_its_words(self):
        answer = f"{EVENTS}STORY:\n{STORY}\nREQUEST: Please write about a girl who loses a kite."
        (events, story, request), reason = parse_write(answer, SPEC)
        self.assertEqual((story, request, reason, len(events)),
                         (STORY, "Please write about a girl who loses a kite.", None, 4))
        for spec, text, why in ((SPEC | {"terms": ["blue drum"]}, answer, "terms"), (SPEC | {"name": "Omar"}, answer, "terms"),
                                (SPEC, answer.replace(STORY, "Too short. The end."), "word_count"),
                                (SPEC, answer.replace("STORY:", "TALE:"), "form"),
                                (SPEC, answer.replace("Please write", "In 100 words write"), "request")):
            with self.subTest(why):
                self.assertEqual(parse_write(text, spec), (None, why))

    def test_a_name_that_the_story_lacks_is_found(self):
        self.assertEqual(false_names("Tell a story about Omar and Mia", STORY), {"Omar"})
        self.assertEqual(false_names("Tell a story about Mia", STORY), set())


class FinishTests(unittest.TestCase):
    def test_added_demands_are_true_and_the_app_reads_them_the_same_way(self):
        kinds = set()
        for seed in range(400):
            request, claims = finish("Write about a girl who loses something", STORY, random.Random(seed),
                                     ["oak tree"] if seed % 3 == 0 else ())
            kinds |= claims.keys()
            rules = {"word_min": 0, "word_max": 10_000, "required_terms": []} | claims
            self.assertTrue(check_story(STORY, rules)["passed"], request)
            read = constraints_from_request(request)
            self.assertTrue(check_story(STORY, read)["passed"], request)
            self.assertEqual(set(read["required_terms"]), set(claims.get("required_terms", ())), request)
            if seed % 3 == 0:
                self.assertIn('"oak tree"', request)
        self.assertEqual(kinds, {"required_terms", "exact_term_counts", "word_min", "word_max", "paragraph_count"})


class SpecTests(unittest.TestCase):
    def test_specs_vary_and_every_ingredient_reaches_the_prompt(self):
        specs = [make_spec(random.Random(seed)) for seed in range(2000)]
        self.assertGreater(len({spec["who"] for spec in specs}), 1900)
        for key in ("where", "goal", "rule", "object"):
            self.assertTrue(500 < sum(key in spec for spec in specs) < 1800, key)
        for spec in specs[:200]:
            prompt = write_prompt(spec)
            for value in (spec["who"], *(spec[key] for key in ("where", "goal", "rule", "object") if key in spec), *spec["terms"]):
                self.assertIn(value, prompt)

    def test_read_prompt_holds_the_story_and_each_ask(self):
        prompt = read_prompt(STORY, ["topic", "rule", "goal"], VOICES[:3])
        for part in (STORY, ASKS["topic"], ASKS["rule"], ASKS["goal"], *VOICES[:3]):
            self.assertIn(part, prompt)


if __name__ == "__main__":
    unittest.main()
