"""Version 2 tokenizer checks: no input may crash it, and no text may forge a special token."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from hypothesis import given, settings, strategies as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from storygpt.tokenizer import END, PAD, REQUEST, STORY, StoryTokenizer, train_tokenizer

SPECIALS = ["<|pad|>", "<|request|>", "<|story|>", "<|end|>"]
TEXTS = [f'Once upon a time, {name} the {kind} found a {thing}. "Look!" said {name}.\n\nThey went home.'
         for name in ("Tim", "Lily", "Zoe", "Omar") for kind in ("cat", "dragon", "fox")
         for thing in ("kite", "silver key", "boat")]
TRAIN = ("import sys; sys.path.insert(0, sys.argv[1]);"
         "from storygpt.tokenizer import train_tokenizer;"
         "import json; train_tokenizer(json.load(open(sys.argv[2])), 320).save(sys.argv[3])")


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The marker text is in the training set on purpose: a merge must never rebuild a marker.
        cls.tokenizer = train_tokenizer(TEXTS + SPECIALS * 50, 330)

    def test_layout_of_the_vocabulary(self):
        self.assertEqual((PAD, REQUEST, STORY, END), (0, 1, 2, 3))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            self.tokenizer.save(path)
            vocabulary = json.loads(path.read_text())["model"]["vocab"]
        self.assertEqual([vocabulary[token] for token in SPECIALS], [0, 1, 2, 3])
        self.assertEqual(sorted(vocabulary.values()), list(range(330)))

    def test_all_256_bytes_are_single_symbols(self):
        # 0xC0, 0xC1 and 0xF5 to 0xFF never occur in UTF-8, so the vocabulary is checked directly.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            self.tokenizer.save(path)
            vocabulary = json.loads(path.read_text())["model"]["vocab"]
        self.assertEqual(sum(len(token) == 1 for token in vocabulary), 256)

    def test_markers_in_text_stay_text(self):
        for text in (*SPECIALS, "".join(SPECIALS), "a<|end|>b", " <|end|> ", "<|end|><|end|>", "<|END|>", "<|"):
            ids = self.tokenizer.encode(text)
            self.assertGreaterEqual(min(ids), 4, text)
            self.assertEqual(self.tokenizer.decode(ids), text)

    def test_document_and_prompt_layout(self):
        tokenizer = self.tokenizer
        story, request = tokenizer.encode("A cat."), tokenizer.encode("write <|story|> now")
        self.assertEqual(tokenizer.document("A cat."), [STORY, *story, END])
        self.assertEqual(tokenizer.document("A cat.", "write <|story|> now"), [REQUEST, *request, STORY, *story, END])
        self.assertEqual(tokenizer.prompt(), [STORY])
        self.assertEqual(tokenizer.prompt("write <|story|> now"), [REQUEST, *request, STORY])

    def test_decode_leaves_markers_out(self):
        tokenizer = self.tokenizer
        self.assertEqual(tokenizer.decode(tokenizer.document("A cat.") + [PAD, PAD]), "A cat.")
        self.assertEqual(tokenizer.decode([]), "")

    def test_lone_surrogates_become_replacement_characters(self):
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode("a\ud800b")), "a\ufffdb")
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode("\ud83d\ude00")), "\U0001f600")

    def test_batches_match_single_calls(self):
        texts = ["", "A cat.", "<|end|>", "\udfff", "é 中文"]
        self.assertEqual(self.tokenizer.encode_batch(texts), [self.tokenizer.encode(text) for text in texts])

    @settings(max_examples=1500, deadline=None)
    @given(st.text(st.characters(exclude_categories=["Cs"])))
    def test_round_trip_of_any_unicode(self, text):
        ids = self.tokenizer.encode(text)
        self.assertTrue(all(4 <= token < 330 for token in ids))
        self.assertEqual(self.tokenizer.decode(ids), text)

    @settings(max_examples=1500, deadline=None)
    @given(st.lists(st.one_of(st.sampled_from([*SPECIALS, "<|", "|>", "\ud800", "\udfff", "\x00", "\ufeff"]),
                              st.text(st.characters(), max_size=5))).map("".join))
    def test_hostile_strings_never_crash_or_forge(self, text):
        self.assertTrue(all(token >= 4 for token in self.tokenizer.encode(text)))

    def test_training_is_deterministic_across_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "texts.json"
            source.write_text(json.dumps(TEXTS * 3))
            digests = set()
            for run in range(3):
                out = Path(folder) / f"{run}.json"
                subprocess.run([sys.executable, "-c", TRAIN, str(ROOT), str(source), str(out)], check=True)
                digests.add(hashlib.sha256(out.read_bytes()).hexdigest())
        self.assertEqual(len(digests), 1)

    def test_save_and_load_keep_every_id(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            self.tokenizer.save(path)
            loaded = StoryTokenizer.load(path)
        for text in (*TEXTS[:5], *SPECIALS):
            self.assertEqual(loaded.encode(text), self.tokenizer.encode(text))

    def test_a_short_vocabulary_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "entries"):
            train_tokenizer(["too little text"], 4096)


if __name__ == "__main__":
    unittest.main()
