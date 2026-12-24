"""Cased byte-level BPE. Text can never produce the four special IDs."""

import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PAD, REQUEST, STORY, END = 0, 1, 2, 3
SPECIALS = ["<|pad|>", "<|request|>", "<|story|>", "<|end|>"]


def _valid(text):
    """Join surrogate pairs and turn lone surrogates, which UTF-8 cannot hold, into U+FFFD."""
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


class StoryTokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self):
        return self._tokenizer.get_vocab_size()

    def save(self, path):
        Path(path).write_text(self._tokenizer.to_str(pretty=True), encoding="utf-8")

    def encode(self, text):
        return self._tokenizer.encode(_valid(text)).ids

    def encode_batch(self, texts):
        return [encoding.ids for encoding in self._tokenizer.encode_batch([_valid(text) for text in texts])]

    def decode(self, ids):
        """Text of the ordinary tokens. Special IDs are left out."""
        return self._tokenizer.decode([token for token in ids if token > END])

    def document(self, story, request=None):
        return [*self.prompt(request), *self.encode(story), END]

    def prompt(self, request=None):
        return [STORY] if request is None else [REQUEST, *self.encode(request), STORY]


def train_tokenizer(texts, vocab_size=4096):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIALS, show_progress=False,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet())))
    if tokenizer.get_vocab_size() != vocab_size:
        raise ValueError(f"The texts give {tokenizer.get_vocab_size()} entries, not {vocab_size}")
    # Registered special tokens are matched inside plain text. As ordinary vocabulary entries they cannot be:
    # the pre-tokenizer splits letters from punctuation, so no merge can spell one.
    document = json.loads(tokenizer.to_str())
    document["added_tokens"] = []
    return StoryTokenizer(Tokenizer.from_str(json.dumps(document)))
