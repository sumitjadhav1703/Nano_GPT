"""Fine-tuning a ready-made chat model: which tokens it reads, which it learns, and what it writes."""

from pathlib import Path
import random
import sys
import unittest

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from storygpt import ready
from storygpt.data import pack
from storygpt.generate import Sampler
from storygpt.tokenizer import train_tokenizer
from test_v2_data import make_story

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
STORIES = [make_story(random.Random(number), "\n\n") for number in range(40)]
REQUESTS = [f"Tell me story number {number}." for number in range(40)]


def chat_tokenizer():
    inner = Tokenizer(models.BPE())
    inner.pre_tokenizer, inner.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    inner.train_from_iterator([*STORIES, *REQUESTS], trainers.BpeTrainer(
        vocab_size=600, special_tokens=["<|im_start|>", "<|im_end|>"], show_progress=False,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet())))
    return PreTrainedTokenizerFast(tokenizer_object=inner, eos_token="<|im_end|>", pad_token="<|im_end|>",
                                   chat_template=TEMPLATE)


def tiny_model(tokenizer):
    torch.manual_seed(1)
    return LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                        tie_word_embeddings=True, eos_token_id=tokenizer.eos_token_id,
                                        pad_token_id=tokenizer.pad_token_id, bos_token_id=None)).eval()


class ReadyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = chat_tokenizer()
        cls.model = tiny_model(cls.tokenizer)
        cls.examples = [ready.encode(cls.tokenizer, *pair) for pair in zip(REQUESTS, STORIES, strict=True)]

    def test_pairs_come_back_from_packed_rows_exactly(self):
        own = train_tokenizer([*STORIES, *REQUESTS], 560)
        documents = [own.document(story, None if number % 4 == 0 else request)
                     for number, (request, story) in enumerate(zip(REQUESTS, STORIES, strict=True))]
        rows = np.stack(list(pack(documents)))
        self.assertLess(len(rows), 30)  # several documents in a row
        self.assertCountEqual(ready.pairs(rows, own), [(request, story) for number, (request, story) in enumerate(
            zip(REQUESTS, STORIES, strict=True)) if number % 4])

    def test_the_model_reads_its_own_chat_format_and_learns_the_story_with_its_end(self):
        for (ids, start), request, story in zip(self.examples, REQUESTS, STORIES, strict=True):
            self.assertEqual(self.tokenizer.decode(ids[:start]),
                             f"<|im_start|>user\n{request}<|im_end|>\n<|im_start|>assistant\n")
            self.assertEqual(self.tokenizer.decode(ids[start:]), f"{story}<|im_end|>")

    def test_a_batch_loss_is_the_sum_over_the_stories_alone(self):
        chosen = [self.examples[number] for number in (3, 0, 7)]
        self.assertGreater(len({len(ids) for ids, _ in chosen}), 1)
        expected = count = 0
        for ids, start in chosen:
            logits = self.model(torch.tensor([ids])).logits[0].log_softmax(-1)
            for place in range(start, len(ids)):
                expected -= logits[place - 1, ids[place]].item()
                count += 1
        loss, targets = ready.summed_loss(self.model, *ready.collate(chosen, self.tokenizer.pad_token_id))
        self.assertEqual(int(targets), count)
        self.assertAlmostEqual(loss.item(), expected, delta=1e-3 * expected)

    def test_batches_use_every_example_once_and_respect_the_size(self):
        batches = ready.batches(self.examples, 700, random.Random(1))
        self.assertCountEqual([tuple(ids) for batch in batches for ids, _ in batch], [tuple(ids) for ids, _ in self.examples])
        for batch in batches:
            self.assertLessEqual(len(batch) * max(len(ids) for ids, _ in batch), 700)
        self.assertLess(len(batches), len(self.examples))
        padding = sum(max(len(i) for i, _ in b) * len(b) - sum(len(i) for i, _ in b) for b in batches)
        self.assertLess(padding / sum(len(ids) for ids, _ in self.examples), .1)
        self.assertNotEqual(batches, ready.batches(self.examples, 700, random.Random(2)))
        with self.assertRaises(ValueError):
            ready.batches(self.examples, 20, random.Random(1))

    def test_the_held_out_part_is_small_and_depends_only_on_the_story(self):
        held = [ready.held_out(f"{story} {number}") for number in range(100) for story in STORIES]
        self.assertTrue(.01 < sum(held) / len(held) < .03)
        self.assertEqual(held[:40], [ready.held_out(f"{story} 0") for story in STORIES])

    def test_the_step_count_shrinks_only_when_time_is_short(self):
        self.assertEqual(ready.steps_that_fit(1000, 20, 40, 2100), 1000)
        self.assertEqual(ready.steps_that_fit(1000, 20, 40, 1000), 500)
        self.assertEqual(ready.steps_that_fit(1000, 20, 40, 10), 21)  # at least one more step

    def test_greedy_writing_equals_a_plain_loop(self):
        prompt = ready.prompt(self.tokenizer, REQUESTS[0])
        ids = list(prompt)
        with torch.inference_mode():
            for _ in range(25):
                ids.append(int(self.model(torch.tensor([ids])).logits[0, -1].argmax()))
                if ids[-1] == self.tokenizer.eos_token_id:
                    break
        text, finished = ready.write(self.model, self.tokenizer, REQUESTS[0], Sampler(0), 1, max_new_tokens=25)
        self.assertEqual(text, self.tokenizer.decode(ids[len(prompt):], skip_special_tokens=True))
        self.assertEqual(finished, ids[-1] == self.tokenizer.eos_token_id)

    def test_a_seed_repeats_a_story_and_another_seed_changes_it(self):
        texts = [ready.write(self.model, self.tokenizer, "Hi", Sampler(1), seed, max_new_tokens=30)[0] for seed in (1, 1, 2)]
        self.assertEqual(texts[0], texts[1])
        self.assertNotEqual(texts[0], texts[2])

    def test_a_typed_request_reads_like_a_training_request(self):
        read = []
        hook = self.model.model.embed_tokens.register_forward_pre_hook(lambda _, inputs: read.append(inputs[0].tolist()))
        try:
            ready.write(self.model, self.tokenizer, " Use “café” –  it’s good ", Sampler(0), 1, max_new_tokens=1)
        finally:
            hook.remove()
        self.assertEqual(read[0], [ready.prompt(self.tokenizer, 'Use "cafe" - it\'s good')])

    def test_writing_stops_at_the_end_token(self):
        eos = self.tokenizer.eos_token_id
        hook = self.model.lm_head.register_forward_hook(lambda _, __, out: out.index_fill(-1, torch.tensor([eos]), 1e4))
        try:
            self.assertEqual(ready.write(self.model, self.tokenizer, "Hi", Sampler(.7), 1), ("", True))
        finally:
            hook.remove()

    def test_no_update_without_cloud_cuda(self):
        with self.assertRaisesRegex(RuntimeError, "Cloud CUDA"):
            ready.update(self.model, None, None, [ready.collate(self.examples[:2], 0)], 1e-4)


if __name__ == "__main__":
    unittest.main()
