"""Swapped words: the same change in the request and the story, and nothing else."""

from pathlib import Path
import random
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from storygpt.checks import check_story, constraints_from_request
from storygpt.copying import invent, swap
from storygpt.names import FEMALE, MALE

REQUEST = 'Tell me a story about a kite that gets stuck. Use the word "kite" exactly four times.'
STORY = ("Once there was a kite. The kite loved the wind.\n\nKites fly high, but this kite got stuck! \"Help,\" said the kite."
         " An old owl saw the kite's tail and pulled.")


def swaps(request, story, count=60):
    return [swap(request, story, random.Random(number)) for number in range(count)]


def new_word(before, after):
    """The one word of `after` that `before` does not have, in lower case and without a plural s."""
    words = [set(re.findall(r"[a-z]+", text.lower())) for text in (before, after)]
    return min(words[1] - words[0] - {"a", "an"}, key=len)


class SwapTests(unittest.TestCase):
    def test_every_form_changes_in_both_texts_and_nothing_else_does(self):
        for request, story in swaps(REQUEST, STORY):
            new = new_word(REQUEST, request)
            self.assertNotIn("kite", (request + story).lower())
            self.assertIn(f"{new}s fly".capitalize(), story)
            self.assertIn(f"{new}'s tail", story)
            for before, after in ((REQUEST, request), (STORY, story)):
                back = after.replace(new.capitalize(), "Kite").replace(new, "kite")
                self.assertEqual(re.sub(r"\ban kite", "a kite", back), before)

    def test_the_article_fits_the_new_word(self):
        seen = set()
        for request, story in swaps(REQUEST, STORY, 300) + swaps("A tale about an owl", "An owl sat. It was an owl.", 300):
            for article, word in re.findall(r"\b([Aa]n?) ([a-z]+)", f"{request} {story}"):
                if word not in ("story", "tale", "old"):
                    self.assertEqual(article.lower(), "an" if word[0] in "aeiou" else "a", (article, word))
                    seen.add(article)
        self.assertEqual(seen, {"a", "an", "A", "An"})

    def test_demands_that_code_checks_stay_true(self):
        limits = {"word_min": 1, "word_max": 200}
        self.assertFalse(check_story(STORY, constraints_from_request(REQUEST) | limits)["terms_met"])  # five, not four
        request = REQUEST.replace("four", "five")
        for changed, story in swaps(request, STORY):
            rules = constraints_from_request(changed) | limits
            self.assertNotIn("kite", rules["exact_term_counts"])
            self.assertTrue(check_story(story, rules)["terms_met"], changed)

    def test_a_name_becomes_an_invented_name(self):
        request, story = "A story about a girl named Lily.", "Lily ran. \"LILY!\" Mom called. It was Lily's hat."
        for changed, text in swaps(request, story):
            name = re.search(r"named (\w+)\.", changed)[1]
            self.assertTrue(name.istitle())
            self.assertNotIn(name, FEMALE | MALE)
            self.assertEqual(text, story.replace("Lily", name).replace("LILY", name.upper()))

    def test_nothing_to_copy_gives_none(self):
        for request, story in (("Tell me a story.", STORY),                                  # no word to copy
                               ("A story about a boat.", STORY),                             # only in the request
                               ("A story about a happy day.", "It was a happy day. A day!"),  # everyday words
                               ("A story about a puppy.", "The puppy ran. Two puppies ran."),  # an odd plural
                               ("A story about a mouse.", "The mouse ran. The mice ran."),
                               ("A story about Rose.", "Rose had a red rose. Rose ran."),     # also a plain word
                               ("A story about Sam.", "Sam ran. Sammy ran. Sam sat.")):       # a nickname
            with self.subTest(request):
                self.assertEqual({swap(request, story, random.Random(number)) for number in range(40)}, {None})

    def test_longer_words_that_only_contain_the_word_stay(self):
        for request, story in swaps("A story about a cat.", "The cat ran to catch a catfish."):
            self.assertTrue(story.endswith("ran to catch a catfish."), story)
            self.assertNotIn("The cat ", story)

    def test_a_plan_at_the_end_of_the_request_changes_too(self):
        for request, _ in swaps("A story about a kite\nPlan: The kite is lost; a kite returns.", STORY):
            self.assertNotIn("kite", request)
            self.assertIn("\nPlan: The ", request)

    def test_same_seed_same_swap(self):
        self.assertEqual(swaps(REQUEST, STORY), swaps(REQUEST, STORY))


class InventTests(unittest.TestCase):
    def test_words_are_many_and_readable(self):
        words = [invent(random.Random(number)) for number in range(20_000)]
        self.assertGreater(len(set(words)), 15_000)
        for word in words:
            self.assertRegex(word, r"\A[a-z]{4,12}\Z")
            self.assertRegex(word, "[aeiou]")
            self.assertFalse(word.endswith("s"), word)  # it would read as a plural
            self.assertNotRegex(word, "fuck|shit|cunt|dick|cock|nig|fag|tit|sex|rape|cum|slut|piss|poo|kill|nazi")

    def test_a_new_word_never_stands_in_the_text_already(self):
        taken = {invent(random.Random(number)) for number in range(50)}
        story = f"The kite met {' '.join(sorted(taken))}."
        for number in range(50):
            _, changed = swap("A story about a kite.", story, random.Random(number))
            self.assertEqual(len(set(re.findall(r"[a-z]+", changed.lower())) - {"the", "met"}), len(taken) + 1)


if __name__ == "__main__":
    unittest.main()
