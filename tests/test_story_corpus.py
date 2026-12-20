"""Check the near-duplicate index against exhaustive five-word Jaccard comparisons."""

from fractions import Fraction
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import prepare_story_corpus as tool

OPENINGS = ["once upon a time, there was a little girl named lily",
            "once upon a time, there was a small boy called tim"]


def story_words(number):
    """Forty words, giving 36 distinct shingles of which seven come from a shared opening."""
    return OPENINGS[number % 2].split() + [f"s{number}w{i}" for i in range(29)]


def index_stories(stories, common=None):
    index = tool.PrefixMatches(common)
    for story in stories:
        grams = tool.shingles(story)
        index.add(story, grams, index.prefix(grams))
    return index


def jaccard(left, right):
    return Fraction(len(left & right), len(left | right))


class StoryCorpusTests(unittest.TestCase):
    def test_index_matches_exhaustive_jaccard_with_and_without_table(self):
        rng = random.Random(1337)
        bases = [story_words(number) for number in range(40)]
        queries = []
        for base in bases:
            fresh = [f"new{len(queries)}x{i}" for i in range(10)]
            # With 36 shingles, replacing four or adding nine at an end is exactly 80%.
            for count in (3, 4, 5):
                queries += [base[:-count] + fresh[:count], fresh[:count] + base[count:]]
            for count in (8, 9, 10):
                queries += [base + fresh[:count], fresh[:count] + base]
            queries += [base[:-7], base[:-8]]
            for _ in range(10):
                variant = list(base)
                for position in rng.sample(range(len(base)), rng.randint(1, 3)):
                    variant[position] = rng.choice(fresh)
                queries.append(variant[:len(base) - rng.randint(0, 4)])

        stories = [" ".join(base) for base in bases]
        # Sample every story twice. Shared shingles then sort last, the tightest case for the prefix.
        table = tool.common_grams(story for story in stories for _ in range(20))
        self.assertTrue(table)
        stored = [tool.shingles(story) for story in stories]
        threshold = Fraction(4, 5)
        for label, common in (("no table", None), ("table", table)):
            index = index_stories(stories, common)
            scores = []
            for words in queries:
                grams = tool.shingles(" ".join(words))
                best = max(jaccard(grams, other) for other in stored)
                scores.append(best)
                with self.subTest(index=label, jaccard=best, story=" ".join(words)):
                    self.assertEqual(index.matches(grams, index.prefix(grams)), best >= threshold)
            self.assertIn(threshold, scores)
            self.assertTrue(any(threshold < score < Fraction(17, 20) for score in scores))
            self.assertTrue(any(Fraction(3, 4) < score < threshold for score in scores))

    def test_table_counts_phrases_repeated_across_every_tenth_story(self):
        stories = ["only these five words here"] * 9
        stories = ["a shared opening phrase again one", *stories, "a shared opening phrase again two", *stories]
        self.assertEqual(tool.common_grams(iter(stories)),
                         {hash(("a", "shared", "opening", "phrase", "again")): 2})

    def test_common_opening_does_not_rebuild_unrelated_stories(self):
        stories = [" ".join(story_words(number)) for number in range(0, 400, 2)]
        index = index_stories(stories, tool.common_grams(stories))
        unrelated = " ".join(story_words(1000))
        near_duplicate = stories[7] + " extra"
        for query, expected, limit in ((unrelated, False, 0), (near_duplicate, True, 1)):
            grams = tool.shingles(query)
            prefix = index.prefix(grams)
            with patch.object(tool, "shingles", wraps=tool.shingles) as rebuilt:
                self.assertEqual(index.matches(grams, prefix), expected)
            self.assertLessEqual(rebuilt.call_count, limit)


if __name__ == "__main__":
    unittest.main()
