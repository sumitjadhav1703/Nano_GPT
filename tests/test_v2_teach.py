"""Checks on what the stronger model writes, before any of it can become training data."""

from pathlib import Path
import random
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storygpt.checks import check_story, constraints_from_request
from storygpt.teach import (PROOF_KINDS, RULES, TWISTS, describe_prompt, false_names, finish, join_parts, make_open_spec,
                            make_spec, open_prompt, parse_description, parse_open, parse_story, part_request,
                            write_prompt, wrong_hero)

STORY = ("Mia had a red kite. She took the kite to the hill behind her house, because the wind was strong there. "
         "The kite went up and up, and Mia laughed.\n\nThen the string broke. The red kite flew over the trees and "
         "was gone. Mia looked in the bushes and behind the shed, but she did not see it. She sat down and felt sad.\n\n"
         "A small bird came to the fence and began to sing. Mia followed the bird to the old oak tree. The kite was "
         "on a low branch, and its tail moved in the wind. Mia climbed on a stone and pulled the kite down.\n\n"
         "She thanked the bird and gave it some bread. Then she tied a new string to her kite and ran home to show "
         "her dad what she had found.")
EVENTS = "EVENTS:\n- Mia flies her red kite\n- The string breaks\n2. A bird leads Mia to a tree\n- Mia gets the kite back.\n"
SPEC = {"terms": ["oak tree"], "name": "Mia", "paragraphs": 4, "who": "a girl named Mia"}
PARTS = {"about": "a girl who loses her kite", "start": "Mia flies a kite, but the string breaks.",
         "rule": "A bird must help her.", "ending": "It should end at home."}


def description(**changes):
    parts = {"about": "A girl who loses her kite.", "start": "Mia flies a kite, but the string breaks.",
             "proof": "Mia followed the bird to the old oak tree.", "rule": "A bird must help her", "ending": "It should end at home."} | changes
    return EVENTS + "\n".join(f"{name.upper()}: {text}" for name, text in parts.items())


class ParseTests(unittest.TestCase):
    def test_reads_events_and_parts(self):
        events, parts = parse_description(description(), STORY)
        self.assertEqual(events, ["Mia flies her red kite", "The string breaks", "A bird leads Mia to a tree",
                                  "Mia gets the kite back"])
        self.assertEqual(parts, PARTS)

    def test_a_bad_part_is_left_out(self):
        for name, text in (("rule", "A bird helps her."), ("about", 'a girl who says "kite"'), ("ending", "Happy."),
                           ("start", "This story is about Mia and a kite."), ("about", "a girl. She has a kite"),
                           ("rule", "The story must have 3 paragraphs."), ("ending", "It must end in 100 words.")):
            with self.subTest(text):
                self.assertEqual(parse_description(description(**{name: text}), STORY)[1],
                                 {key: value for key, value in PARTS.items() if key != name})
        self.assertIsNone(parse_description(description(about="x", start="x"), STORY))

    def test_the_hero_must_be_the_one_the_code_picked(self):
        for about, who, wrong in (("a boy who grows a plant", "a patient beetle named Rufus", True),
                                  ("a Girl who mends an apron", "an icy cat named Zuri", True),
                                  ("a duck who helps a boy", "a good duck named Sean", False),
                                  ("a girl who finds a telescope", "a shiny girl", False),
                                  ("a bus driver and a child", "a shy bus driver named Tom", False),
                                  ("a kidney bean's trip", "a round bean", False)):
            with self.subTest(about):
                self.assertEqual(wrong_hero(about, who), wrong)

    def test_a_rule_needs_a_proof_that_stands_in_the_story(self):
        for proof, good in (("mia looked in the bushes", False), ("Mia  looked in the bushes and behind the shed", True),
                            ('"Mia laughed."', False), ("Mia looked in the bush", False), ("", False),
                            ("She sat down and felt sad", True), ("She sat down and felt very sad.", False)):
            with self.subTest(proof):
                self.assertEqual("rule" in parse_description(description(proof=proof), STORY)[1], good)

    def test_refuses_descriptions_in_another_form(self):
        good = description()
        for bad in (good.replace("ABOUT", "TOPIC"), good.replace("EVENTS:", "Sure! EVENTS:"), "", good[:60],
                    "EVENTS:\n- One\n" + good.partition("back.\n")[2]):
            with self.subTest(bad[:20]):
                self.assertIsNone(parse_description(bad, STORY))

    def test_a_written_story_must_be_clean_and_keep_its_words(self):
        answer = f"{EVENTS}STORY:\n{STORY}"
        self.assertEqual(parse_story(answer, SPEC), (STORY, None))
        for spec, text, why in ((SPEC | {"terms": ["blue drum"]}, answer, "terms"), (SPEC | {"name": "Omar"}, answer, "terms"),
                                (SPEC, answer.replace(STORY, "Too short. The end."), "word_count"),
                                (SPEC, answer.replace("STORY:", "TALE:"), "form")):
            with self.subTest(why):
                self.assertEqual(parse_story(text, spec), (None, why))

    def test_a_name_that_the_story_lacks_is_found(self):
        self.assertEqual(false_names("Tell a story about Omar and Mia", STORY), {"Omar"})
        self.assertEqual(false_names("Tell a story about Mia", STORY), set())


class JoinTests(unittest.TestCase):
    def test_requests_are_whole_varied_and_hold_only_the_given_parts(self):
        found = [join_parts(PARTS, random.Random(seed)) for seed in range(3000)]
        self.assertGreater(len(set(found)), 1500)
        for request in found:
            self.assertRegex(request, r"^[A-Z].*[.?]$")
            self.assertNotRegex(request, r"\.\.|\?\.|  |\ba [aeiou]|: [a-z]")
            self.assertTrue(PARTS["about"] in request or PARTS["start"] in request, request)
        for name in ("rule", "ending"):
            share = sum(PARTS[name] in request for request in found) / len(found)
            self.assertTrue(.25 < share < .45, share)

    def test_missing_parts_stay_out(self):
        for seed in range(200):
            self.assertIn("a girl who loses her kite", join_parts({"about": PARTS["about"]}, random.Random(seed)))
            self.assertIn(PARTS["start"], join_parts({"start": PARTS["start"]}, random.Random(seed)))

    def test_each_part_can_be_checked_alone(self):
        self.assertEqual([part_request(name, text) for name, text in PARTS.items()],
                         ["Write a story about a girl who loses her kite.",
                          "Mia flies a kite, but the string breaks. Write a story about this.",
                          "Write a story. A bird must help her.", "Write a story. It should end at home."])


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
            prompt = write_prompt(spec, STORY)
            for value in (spec["who"], *(spec[key] for key in ("where", "goal", "rule", "object") if key in spec), *spec["terms"]):
                self.assertIn(value, prompt)
            self.assertIn(STORY, prompt)

    def test_description_prompt_ends_with_the_story(self):
        prompt = describe_prompt(STORY, PROOF_KINDS[0])
        self.assertTrue(prompt.endswith(STORY))
        self.assertIn(PROOF_KINDS[0], prompt)
        shared = [describe_prompt("x", kind).partition("For PROOF, pick")[0] for kind in PROOF_KINDS]
        self.assertEqual(len(set(shared)), 1)  # one long shared beginning, which an engine can cache

    def test_the_examples_in_the_prompt_have_the_form_that_is_asked_for(self):
        examples = describe_prompt("x", "x").split("Example ")[1:]
        for example in examples:
            answer = "EVENTS:" + example.partition("EVENTS:")[2].partition("\n\n")[0]
            events, parts = parse_description(answer, example.partition("STORY:")[2].partition("EVENTS:")[0])
            self.assertEqual(len(parts), 4)
            self.assertIn(len(events), (4, 5, 6))


PLAN = "PLAN:\n- Mia flies her red kite\n- The string breaks\n- A bird leads Mia to a tree\n- Mia gets the kite back\n"


def open_spec(**demands):
    spec = make_open_spec(random.Random(0))
    return spec | {"name": "Mia", "demands": " ".join(demands.get("text", ["Make it 100 to 200 words."])),
                   "constraints": {"word_min": 100, "word_max": 200, "required_terms": [], "exact_term_counts": {},
                                   "forbidden_terms": []} | demands.get("constraints", {})}


def open_answer(premise="Mia loses her kite on a windy day, and only a bird can help her find it.", story=STORY):
    return f"REQUEST: {premise}\n{PLAN}STORY:\n{story}"


class OpenTests(unittest.TestCase):
    """The helper writes the request itself. Code adds the demands it can check, and keeps only true pairs."""

    def test_specs_vary_and_their_demands_read_the_same_in_the_app(self):
        specs = [make_open_spec(random.Random(seed)) for seed in range(3000)]
        self.assertGreater(len({tuple(spec["seeds"]) for spec in specs}), 2500)
        self.assertGreater(len({spec["voice"] for spec in specs}), 6)
        self.assertEqual({spec["twist"] for spec in specs} - {None}, set(TWISTS))
        kinds = set()
        for spec in specs:
            read = constraints_from_request("Write a story about a kite. " + spec["demands"])
            wanted = spec["constraints"]
            kinds |= {key for key, value in wanted.items() if value}
            self.assertEqual((read["word_min"], read["word_max"]), (wanted["word_min"], wanted["word_max"]), spec["demands"])
            self.assertEqual(sorted(read["required_terms"]), sorted(wanted["required_terms"]), spec["demands"])
            self.assertEqual(read["exact_term_counts"], wanted["exact_term_counts"], spec["demands"])
            self.assertEqual(sorted(read["forbidden_terms"]), sorted(wanted["forbidden_terms"]), spec["demands"])
            self.assertEqual(read.get("paragraph_count"), wanted.get("paragraph_count"), spec["demands"])
            self.assertTrue(80 <= wanted["word_min"] < wanted["word_max"] <= 250)
        self.assertEqual(kinds, {"word_min", "word_max", "required_terms", "exact_term_counts", "forbidden_terms",
                                 "paragraph_count"})

    def test_simple_specs_have_one_thing_no_place_and_at_most_one_word_demand(self):
        for seed in range(1000):
            spec = make_open_spec(random.Random(seed), simple=True)
            wanted = spec["constraints"]
            self.assertEqual((len(spec["seeds"]), spec["place"]), (1, None))
            self.assertEqual((wanted["forbidden_terms"], wanted.get("paragraph_count")), ([], None))
            self.assertLessEqual(len(wanted["required_terms"]), 1)
            read = constraints_from_request("Write a story about a kite. " + spec["demands"])
            self.assertEqual(sorted(read["required_terms"]), wanted["required_terms"], spec["demands"])
            self.assertIn(f'"{spec["seeds"][0]}"', open_prompt(spec))
        self.assertEqual(make_open_spec(random.Random(5)), make_open_spec(random.Random(5), simple=False))

    def test_the_old_rules_are_kept_and_the_failed_kinds_are_added(self):
        self.assertLessEqual(set(RULES), set(TWISTS))
        self.assertGreaterEqual(len(TWISTS), len(RULES) + 8)

    def test_every_ingredient_reaches_the_prompt(self):
        for seed in range(300):
            spec = make_open_spec(random.Random(seed))
            prompt = open_prompt(spec)
            low, high = spec["constraints"]["word_min"], spec["constraints"]["word_max"]
            target = re.search(r"Length: (\d+) to (\d+) words", prompt)  # the helper wrote far too short without it
            self.assertTrue(target and low < int(target[1]) < int(target[2]) < high, prompt)
            sentences = re.search(r"write (\d+) to (\d+) sentences", prompt)  # sentences are easier to count than words
            self.assertTrue(sentences and int(sentences[1]) * 10 >= low and int(sentences[2]) * 10 <= high, prompt)
            self.assertIn(f"shorter than {low} words is thrown away", prompt)
            self.assertIn("full, natural sentences", prompt)
            wanted = spec["constraints"]
            for word, count in wanted["exact_term_counts"].items():
                self.assertIn(f'- Use the word "{word}" exactly {count} times', prompt)
            for word in wanted["forbidden_terms"]:
                self.assertIn(f'- Never use the word "{word}"', prompt)
            if "paragraph_count" in wanted:
                self.assertIn(f"- Exactly {wanted['paragraph_count']} paragraphs", prompt)
            for value in (*spec["seeds"], spec["voice"], spec["demands"], *([spec["twist"]] if spec["twist"] else []),
                          *([spec["name"]] if spec["name"] else [])):
                self.assertIn(value, prompt)

    def test_a_good_answer_gives_the_full_request_plan_and_story(self):
        spec = open_spec(text=['Use "oak tree".', "Make it 100 to 200 words."],
                         constraints={"required_terms": ["oak tree"]})
        got = parse_open(open_answer(), spec)
        self.assertEqual(got["request"], 'Mia loses her kite on a windy day, and only a bird can help her find it. '
                                         'Use "oak tree". Make it 100 to 200 words.')
        self.assertEqual(got["plan"], ["Mia flies her red kite", "The string breaks", "A bird leads Mia to a tree",
                                       "Mia gets the kite back"])
        self.assertEqual(got["story"], STORY)
        self.assertTrue(check_story(STORY, constraints_from_request(got["request"]))["passed"])

    def test_answers_that_break_a_demand_are_refused(self):
        cases = {
            "the story misses a word": (open_spec(text=['Use "lantern".', "Make it 100 to 200 words."],
                                                  constraints={"required_terms": ["lantern"]}), open_answer()),
            "the story uses a forbidden word": (open_spec(text=['Do not use the word "kite".', "Make it 100 to 200 words."],
                                                          constraints={"forbidden_terms": ["kite"]}), open_answer()),
            "a wrong count": (open_spec(text=['Use "kite" exactly twice.', "Make it 100 to 200 words."],
                                        constraints={"required_terms": ["kite"], "exact_term_counts": {"kite": 2}}), open_answer()),
            "too long": (open_spec(text=["Make it 80 to 120 words."], constraints={"word_min": 80, "word_max": 120}), open_answer()),
            "no name in the request": (open_spec(), open_answer(premise="A girl loses her kite on a windy day.")),
            "the premise changes the demands": (open_spec(), open_answer(premise='Mia loses her kite. Use "bird" in it.')),
            "the premise states a length": (open_spec(), open_answer(premise="Mia loses her kite. Keep it to 50 words.")),
            "no plan": (open_spec(), f"REQUEST: Mia loses her kite.\nSTORY:\n{STORY}"),
            "no story": (open_spec(), f"REQUEST: Mia loses her kite.\n{PLAN}STORY:\n"),
            "a premise that is too short": (open_spec(), open_answer(premise="Mia.")),
        }
        for name, (spec, answer) in cases.items():
            with self.subTest(name):
                self.assertIsNone(parse_open(answer, spec))


if __name__ == "__main__":
    unittest.main()
