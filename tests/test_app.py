"""Workbench regressions using Streamlit and the CPU inference checkpoint."""

import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
import torch

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "weights/best.pt"
OPENING = "Once upon a time, a fox found"
sys.path.insert(0, str(ROOT / "nanogpt"))
from model import build_model, encode


class WorkbenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
        cls.reference = build_model(cls.checkpoint["config"], torch.device("cpu"))
        cls.reference.load_state_dict(cls.checkpoint["weights"], strict=True)
        cls.reference.eval()

    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous_threads)

    def open_app(self, checkpoint=CHECKPOINT):
        path_override = patch.dict(os.environ, {"TINYVERSE_CHECKPOINT": str(checkpoint)})
        path_override.start()
        self.addCleanup(path_override.stop)
        return self.run_app(AppTest.from_file(str(ROOT / "nanogpt/app.py")))

    def run_app(self, app):
        result = app.run(timeout=20)
        self.assertFalse(result.exception)
        return result

    def submit(self, app):
        return self.run_app(next(button for button in app.button
                                 if button.label == "Continue story").click())

    def expected_probabilities(self, text):
        ids = torch.tensor([encode(text)[-256:]])
        with torch.inference_mode():
            probabilities, values = self.reference(ids)[0][0, -1].softmax(dim=-1).topk(5)
        return [(f"0x{value:02x}", f"{probability:.1%}")
                for value, probability in zip(values.tolist(), probabilities.tolist())]

    def probability_rows(self, app):
        rows = app.table[0].value
        return list(zip(rows["Byte"], rows["Probability"]))

    def test_real_probabilities_and_continuation_persist_on_draft_edits(self):
        app = self.open_app()
        self.assertEqual(app.text_area(key="story_opening").value, OPENING)
        slider = app.slider(key="output_budget")
        self.assertEqual((slider.min, slider.max, slider.value), (16, 128, 80))
        ids = torch.tensor([encode(OPENING)])
        with torch.inference_mode():
            torch.manual_seed(1337)
            generated = self.reference.generate(ids, 80)[0, ids.size(1):]
        expected = bytes(generated.tolist()).decode("utf-8", errors="replace")
        torch.manual_seed(1337)
        self.submit(app)
        first = app.session_state["story_result"]
        self.assertEqual((first["opening"], first["continuation"], first["budget"]),
                         (OPENING, expected, 80))
        self.assertEqual(self.probability_rows(app), self.expected_probabilities(OPENING))
        self.assertEqual(self.probability_rows(app)[0], ("0x20", "91.7%"))
        self.assertEqual(app.table[0].value["Meaning"].iloc[0], "Space")

        app.text_area(key="story_opening").set_value("Another draft")
        self.run_app(app.slider(key="output_budget").set_value(16))
        self.assertEqual(app.session_state["story_result"], first)
        self.assertEqual(self.probability_rows(app), self.expected_probabilities(OPENING))
        self.assertTrue(any(caption.value.startswith("Previous result") for caption in app.caption))

    def test_example_selection_and_multibyte_base_context(self):
        app = self.open_app()
        self.run_app(app.selectbox(key="example_opening").select("The paper boat"))
        self.assertIn("boat", app.text_area(key="story_opening").value.lower())

        opening = "é" * 150 + "end"
        self.run_app(app.text_area(key="story_opening").set_value(opening))
        self.assertTrue(any("303 / 256 UTF-8 bytes" in caption.value for caption in app.caption))
        app.slider(key="output_budget").set_value(16)
        self.submit(app)
        self.assertTrue(app.session_state["story_result"]["uses_tail"])
        self.assertEqual(self.probability_rows(app), self.expected_probabilities(opening))

    def test_blank_and_oversized_supervised_input_do_not_generate(self):
        app = self.open_app()
        app.text_area(key="story_opening").set_value("  ")
        self.submit(app)
        self.assertTrue(app.warning)
        self.assertFalse(app.table)

        with TemporaryDirectory() as folder:
            path = Path(folder) / "supervised-mode.pt"
            torch.save(dict(self.checkpoint, mode="sft"), path)
            app = self.open_app(path)
            app.text_area(key="story_opening").set_value("é" * 125)
            self.submit(app)
            self.assertTrue(app.warning)
            self.assertFalse(app.table)

    def test_checkpoint_failures_render_messages(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            self.assertTrue(self.open_app(path).info)
            path.write_bytes(b"Invalid checkpoint")
            with self.assertLogs(level=logging.ERROR):
                app = self.open_app(path)
            self.assertTrue(app.error)
            self.assertFalse(app.text_area)


if __name__ == "__main__":
    unittest.main()
