"""The helper model's batch logic, with fake answers in place of a model."""

from pathlib import Path
from types import SimpleNamespace
import math
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from cloud.teacher_worker import process, yes_share
from test_v2_teach import EVENTS, SPEC, STORY


class WorkerTests(unittest.TestCase):
    def test_every_answer_and_check_reaches_its_own_task(self):
        read = {"id": "read-1", "kind": "read", "story": STORY, "asks": ["topic", "goal", "rule"], "voices": ["a", "b", "c"]}
        other = read | {"id": "read-2", "story": STORY.replace("Mia", "Ann")}
        write = {"id": "write-1", "kind": "write", "spec": SPEC}
        broken = {"id": "write-2", "kind": "write", "spec": SPEC}
        judge = {"id": "judge-1", "kind": "judge", "item": 1, "request": "JUDGED", "story": "Old story."}
        tasks = [read, judge, write, broken, other]
        ask = "{0}REQUEST 1: first idea {1}\nREQUEST 2: 100 words {1}\nREQUEST 3: third idea {1}"

        def generate(prompts):
            self.assertEqual(len(prompts), 4)
            return [ask.format(EVENTS, "one"), f"{EVENTS}STORY:\n{STORY}\nREQUEST: a written idea", "nonsense",
                    ask.format(EVENTS, "two")]

        asked = []

        def check(prompts):
            asked.extend(prompts)
            return [index / 100 for index in range(len(prompts))]

        first, judged, written, failed, second = process(tasks, generate, check)
        self.assertEqual([r["id"] for r in (first, judged, written, failed, second)], [t["id"] for t in tasks])
        self.assertEqual((first["requests"], first["fits"]), (["first idea one", None, "third idea one"], [0, None, .01]))
        self.assertEqual((judged["fit"], judged["logic"], written["fit"], written["logic"]), (.02, .03, .04, .05))
        self.assertEqual((failed["failed"], failed["answer"]), ("form", "nonsense"))
        self.assertEqual((second["requests"][2], second["fits"][2]), ("third idea two", .07))
        for index, parts in ((1, ("third idea one", "Mia had")), (2, ("JUDGED", "Old story.")), (3, ("Old story.",)),
                             (4, ("a written idea", STORY)), (7, ("third idea two", "Ann had"))):
            for part in parts:
                self.assertIn(part, asked[index])

    def test_yes_share_adds_spellings_and_ignores_other_words(self):
        def output(**odds):
            return SimpleNamespace(logprobs=[{n: SimpleNamespace(decoded_token=token, logprob=math.log(p))
                                              for n, (token, p) in enumerate(odds.items())}])
        self.assertAlmostEqual(yes_share(output(Yes=.5, yes=.1, No=.2, The=.2)), .75)
        self.assertAlmostEqual(yes_share(output(No=.9, yes=.1)), .1)
        self.assertIsNone(yes_share(output(Maybe=1.0)))


if __name__ == "__main__":
    unittest.main()
