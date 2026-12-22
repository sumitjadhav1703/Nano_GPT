"""The helper model's batch logic, with fake answers in place of a model."""

from pathlib import Path
from types import SimpleNamespace
import math
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from cloud.teacher_worker import answer_text, mixed_up, process, yes_share
from test_v2_teach import EVENTS, SPEC, STORY, description, open_answer, open_spec


class WorkerTests(unittest.TestCase):
    def test_every_answer_and_check_reaches_its_own_task(self):
        read = {"id": "read-1", "kind": "read", "story": STORY, "proof_kind": "a trade"}
        other = read | {"id": "read-2", "story": STORY.replace("Mia", "Ann")}
        write = {"id": "write-1", "kind": "write", "spec": SPEC, "proof_kind": "a wish", "example": "EXAMPLE"}
        broken = write | {"id": "write-2"}
        judge = {"id": "judge-1", "kind": "judge", "item": 1, "request": "JUDGED", "story": "Old story."}
        tasks = [read, judge, broken, write, other]
        new = STORY.replace("kite", "drum")
        rounds = [["nonsense", f"{EVENTS}STORY:\n{new}"],
                  [description(about="first"), description(about="the new drum"), description(rule="no rule here")]]
        seen, asked = [], []

        def generate(prompts):
            seen.append(prompts)
            self.assertEqual(len(prompts), len(rounds[0]))
            return rounds.pop(0)

        def check(prompts):
            asked.extend(prompts)
            return [index / 100 for index in range(len(prompts))]

        first, judged, failed, written, second = process(tasks, generate, check)
        self.assertEqual([r["id"] for r in (first, judged, failed, written, second)], [t["id"] for t in tasks])
        self.assertTrue(all("EXAMPLE" in prompt for prompt in seen[0]))
        for prompt, parts in zip(seen[1], ((STORY, "a trade"), (new, "a wish"), ("Ann had", "a trade")), strict=True):
            for part in parts:
                self.assertIn(part, prompt)
        self.assertEqual(first["fits"], {"start": 0, "rule": .01, "ending": .02})
        self.assertEqual((judged["fit"], judged["logic"]), (.03, .04))
        self.assertEqual((failed["failed"], failed["answer"]), ("form", "nonsense"))
        self.assertEqual((written["story"], written["fits"]),
                         (new, {"about": .05, "start": .06, "rule": .07, "ending": .08}))
        self.assertEqual(second["fits"], {"about": .09, "start": .10, "ending": .11})
        self.assertNotIn("example", written)
        for index, parts in ((1, ("A bird must help her", "Mia had")), (3, ("JUDGED", "Old story.")), (4, ("Old story.",)),
                             (5, ("the new drum", new)), (9, ("loses her kite", "Ann had"))):
            for part in parts:
                self.assertIn(part, asked[index])

    def test_open_tasks_are_written_parsed_and_checked(self):
        good = {"id": "open-1", "kind": "open", "spec": open_spec()}
        bad = good | {"id": "open-2"}
        rounds, asked = [[open_answer(), "nonsense"]], []

        def generate(prompts):
            self.assertTrue(all("REQUEST:" in prompt for prompt in prompts))
            return rounds.pop(0) if prompts else []  # the engine answers no prompts with no answers

        def check(prompts):
            asked.extend(prompts)
            return [index / 10 for index in range(len(prompts))]

        written, failed = process([good, bad], generate, check)
        self.assertEqual(rounds, [])
        self.assertTrue(written["request"].startswith("Mia loses her kite"))
        self.assertEqual((written["story"], written["fit"], written["logic"]), (STORY, 0, .1))
        self.assertEqual(len(written["plan"]), 4)
        self.assertEqual((failed["failed"], failed["answer"]), ("open", "nonsense"))
        self.assertEqual(len(asked), 2)
        self.assertIn(written["request"], asked[0])
        self.assertIn(STORY, asked[1])

    def test_mixed_up_answers_are_counted(self):
        def chat(prompts, _):
            texts = [prompt.split()[4].rstrip(".") + "\n" + "\n".join(map(str, range(1, 61))) for prompt in prompts]
            texts[3], texts[7] = texts[7], texts[3]
            texts[9] = texts[9].replace("\n12\n", "\n11\n")
            return [SimpleNamespace(text=text) for text in texts]
        self.assertEqual(mixed_up(chat, dict), 3)

    def test_yes_share_adds_spellings_and_ignores_other_words(self):
        def output(**odds):
            return SimpleNamespace(logprobs=[{n: SimpleNamespace(decoded_token=token, logprob=math.log(p))
                                              for n, (token, p) in enumerate(odds.items())}])
        self.assertAlmostEqual(yes_share(output(Yes=.5, yes=.1, No=.2, The=.2)), .75)
        self.assertAlmostEqual(yes_share(output(No=.9, yes=.1)), .1)
        self.assertIsNone(yes_share(output(Maybe=1.0)))



class ThinkingTests(unittest.TestCase):
    def test_only_the_answer_after_thinking_is_kept(self):
        self.assertEqual(answer_text("<think>\nplan it\n</think>\n\nREQUEST: hi", True), "REQUEST: hi")
        self.assertEqual(answer_text("<think>\nran out of room", True), "")  # cut off while thinking
        self.assertEqual(answer_text("REQUEST: hi", False), "REQUEST: hi")


if __name__ == "__main__":
    unittest.main()
