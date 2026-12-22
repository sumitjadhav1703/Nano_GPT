"""The size ladder writes stories with untouched ready-made models. These checks need no GPU."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud.ladder_worker import messages, rows


class LadderTests(unittest.TestCase):
    requests = [{"id": 7, "request": "A kite that is afraid of wind. 100 to 200 words.", "constraints": {}},
                {"id": 9, "request": "Use \"splash\" twice.", "constraints": {}}]

    def test_the_model_sees_only_the_request(self):
        self.assertEqual(messages(self.requests), [[{"role": "user", "content": request["request"]}]
                                                   for request in self.requests])

    def test_every_attempt_is_kept_in_order_with_its_finish(self):
        outputs = [SimpleNamespace(outputs=[SimpleNamespace(text=" One. ", finish_reason="stop"),
                                            SimpleNamespace(text="Two", finish_reason="length")]),
                   SimpleNamespace(outputs=[SimpleNamespace(text="Three\n", finish_reason="stop"),
                                            SimpleNamespace(text="Four", finish_reason="stop")])]
        got = rows("qwen3-1.7b", self.requests, outputs)
        self.assertEqual([(row["id"], row["attempt"], row["story"], row["finished"]) for row in got],
                         [(7, 0, "One.", True), (7, 1, "Two", False), (9, 0, "Three", True), (9, 1, "Four", True)])
        self.assertEqual({row["model"] for row in got}, {"qwen3-1.7b"})
        self.assertEqual(got[2]["request"], self.requests[1]["request"])

    def test_thinking_is_dropped_and_measured(self):
        outputs = [SimpleNamespace(outputs=[SimpleNamespace(text="<think>\nplan the kite\n</think>\n\nOne.", finish_reason="stop")]),
                   SimpleNamespace(outputs=[SimpleNamespace(text="<think>\nstill going", finish_reason="length")])]
        got = rows("qwen3-4b-think", self.requests, outputs, thinking=True)
        self.assertEqual([(row["story"], row["finished"], row["thought_words"]) for row in got],
                         [("One.", True, 3), ("", False, 2)])

    def test_a_missing_answer_is_an_error(self):
        with self.assertRaises(ValueError):
            rows("m", self.requests, self.requests[:1])


if __name__ == "__main__":
    unittest.main()
