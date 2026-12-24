"""Hard checks of the version 2 model, training loop and cloud launcher. No optimizer step runs here."""

import contextlib
import errno
import io
import json
import math
import os
from pathlib import Path
import runpy
import signal
import stat
import sys
from tempfile import TemporaryDirectory
import time
import types
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from storygpt import train
from storygpt.model import Config, StoryGPT, summed_loss
from test_v2_train import CPU, RUN_FLAGS, TINY_FLAGS, stand_in_update, without_cuda, write_data


def build(config, std=0.1):
    """Weights far from their starting values, so that a wrong part cannot hide."""
    torch.manual_seed(0)
    model = StoryGPT(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(0.5, 1.5) if parameter.ndim == 1 else parameter.normal_(std=std)
    return model


def official_twin(model):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    c = model.config
    twin = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=c.vocab_size, hidden_size=c.width, intermediate_size=c.hidden, num_hidden_layers=c.layers,
        num_attention_heads=c.heads, num_key_value_heads=c.heads, head_dim=c.head_dim, rms_norm_eps=c.norm_eps,
        max_position_embeddings=c.context, hidden_act="silu", tie_word_embeddings=True, attention_bias=False,
        rope_parameters={"rope_type": "default", "rope_theta": c.rope_theta}, attn_implementation="eager"))
    twin.model.load_state_dict(model.state_dict())
    twin.tie_weights()
    return twin


class ModelTests(unittest.TestCase):
    def test_loss_and_every_gradient_equal_the_official_qwen3_on_packed_rows(self):
        real_width = Config(layers=2)  # width, heads, hidden size, vocabulary and context of the long run
        odd = Config(vocab_size=31, context=9, width=12, layers=1, heads=3, hidden=5, rope_theta=50.0, norm_eps=1e-2)
        for config, batch in ((real_width, 2), (odd, 1), (odd, 5)):
            with self.subTest(config=config, batch=batch):
                model = build(config)
                twin = official_twin(model)
                rows = torch.randint(4, config.vocab_size, (batch, config.context + 1))
                rows[:, 0], rows[:, 3], rows[:, 4] = 1, 3, 2  # a document border inside the row
                rows[0, -3:] = 0
                loss, count = summed_loss(model, rows)
                (loss / count).backward()
                labels = rows[:, 1:].masked_fill(rows[:, 1:] == 0, -100)
                expected = F.cross_entropy(twin(rows[:, :-1]).logits.flatten(0, 1), labels.flatten())
                expected.backward()
                self.assertAlmostEqual((loss / count).item(), expected.item(), places=4)
                for name, parameter in twin.model.named_parameters():
                    mine = model.get_parameter(name).grad
                    self.assertLess(((mine - parameter.grad).norm() / parameter.grad.norm()).item(), 1e-3, name)

    def test_a_token_changes_its_own_row_from_its_own_position_only(self):
        config = Config(vocab_size=97, context=24, width=32, layers=2, heads=4, hidden=48)
        model = build(config, std=0.3)
        tokens = torch.randint(1, 97, (2, 24))
        with torch.no_grad():
            before = model(tokens)
            for place in range(24):
                changed = tokens.clone()
                changed[0, place] = (changed[0, place] + 7) % 97
                moved = (model(changed) - before).abs().amax(-1)
                self.assertLess(moved[0, :place].max().item() if place else 0, 1e-4, place)
                self.assertLess(moved[1].max().item(), 1e-4, place)
                self.assertGreater(moved[0, place:].min().item(), 1e-3, place)

    def test_any_split_of_a_full_context_gives_the_same_logits(self):
        config = Config(vocab_size=97, width=32, layers=2, heads=4, hidden=48)
        model, tokens = build(config), torch.randint(1, 97, (2, 512))
        rng = np.random.default_rng(0)
        with torch.no_grad():
            full = model(tokens)
            for _ in range(5):
                cuts = np.sort(rng.choice(np.arange(1, 512), 7, replace=False)).tolist()
                cache = model.new_cache()
                parts = [model(part, cache) for part in tokens.tensor_split([*cuts, 511], 1)]
                torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-4, rtol=1e-4)


class LoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.files = write_data(self.root / "data", train_sizes=(3, 4, 2))
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))

    def run_training(self, out, *flags, update=stand_in_update):
        arguments = ["--data", str(self.root / "data"), "--out", str(out), *RUN_FLAGS, *TINY_FLAGS, *flags]
        with without_cuda(update):
            train.train(train.parse_args(arguments), CPU)

    def test_updates_see_the_file_rows_in_order_through_a_resume_and_the_wrap(self):
        seen, rates = [], []

        def record(model, optimizer, scaler, batches, rate, documents=False):
            self.assertEqual([len(rows) for rows in batches], [2, 2])
            seen.extend(torch.cat(batches).numpy())
            rates.append(rate)
            return stand_in_update(model, optimizer, scaler, batches, rate)

        self.run_training(self.root / "run", "--stop-step", "3", update=record)
        self.run_training(self.root / "run", "--resume", update=record)
        corpus = np.concatenate([self.files[f"train-{number}.bin"] for number in range(3)])
        np.testing.assert_array_equal(np.stack(seen), corpus[np.arange(8 * 4) % 9])
        cosine = [1e-4 + 9e-4 * (1 + math.cos(math.pi * i / 5)) / 2 for i in range(6)]
        np.testing.assert_allclose(rates, [5e-4, 1e-3, *cosine], rtol=1e-9)

    def test_a_full_disk_at_any_write_leaves_a_run_that_resumes_to_the_same_result(self):
        measured = {1: 5.0, 2: 3.0, 3: 4.0, 4: 2.0, 5: 2.5}  # step 4 is the best

        def evaluate(*_):
            return {"mean_loss": measured[current[0]]}

        def update(model, optimizer, scaler, batches, rate, documents=False):
            current[0] = 1 + round(math.log(rate / 1e-3, 0.5))  # the rate halves after every step
            return stand_in_update(model, optimizer, scaler, batches, rate)

        current = [0]
        flags = ["--total-steps", "5", "--eval-every", "1", "--checkpoint-seconds", "0"]
        real, writes, failing = os.fsync, [0], [None]

        def fsync(descriptor):
            writes[0] += 1
            if writes[0] == failing[0]:
                os.ftruncate(descriptor, os.fstat(descriptor).st_size // 2)
                raise OSError(errno.ENOSPC, "No space left on device")
            real(descriptor)

        def result(out):
            metrics = json.loads((out / "metrics.json").read_text())
            lines = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            exports = {name: torch.load(out / name, weights_only=True)["step"] for name in ("model-best.pt", "model-last.pt")}
            self.assertTrue(all(train.is_intact(out / name) for name in exports))
            return metrics["history"], metrics["best_loss"], [(line["step"], line["loss"]) for line in lines], exports

        with (mock.patch.object(train, "evaluate", evaluate), mock.patch("os.fsync", fsync),
              mock.patch.object(train, "lr_at", lambda step, *_: 1e-3 * 0.5 ** step)):
            self.run_training(self.root / "whole", *flags, update=update)
            expected, total = result(self.root / "whole"), writes[0]
            self.assertEqual(expected[3], {"model-best.pt": 4, "model-last.pt": 5})
            self.assertGreater(total, 15)
            for number in range(1, total + 1):
                out = self.root / f"broken-{number}"
                writes[0], failing[0] = 0, number
                with self.assertRaisesRegex(OSError, "No space"):
                    self.run_training(out, *flags, update=update)
                failing[0] = None
                if any(map(train.is_intact, (out / "checkpoints").glob("*.pt"))):
                    self.run_training(out, *flags, "--resume", update=update)
                    self.assertEqual(result(out), expected, f"write {number}")
                else:
                    self.assertLessEqual(number, 4, "the first checkpoint comes after the first export")


STUBBORN_MONITOR = """#!/bin/sh
trap '' TERM
echo ready
for second in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do sleep 1; done
"""


class CloudJobTests(unittest.TestCase):
    def test_a_stuck_gpu_monitor_cannot_cost_the_finished_run_its_receipt(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("bin", "input/data", "working"):
                (root / name).mkdir(parents=True)
            monitor = root / "bin/nvidia-smi"
            monitor.write_text(STUBBORN_MONITOR)
            monitor.chmod(monitor.stat().st_mode | stat.S_IXUSR)
            (root / "input/data/manifest.json").write_text("{}")
            from cloud import common
            finished = types.SimpleNamespace(wait=lambda *_, **__: 0, poll=lambda: 0)
            job = {"manifest_sha256": common.digest(root / "input/data/manifest.json"),
                   "arms": [{"name": "long", "gpus": [0, 1], "options": {"wall-seconds": 60}}]}
            started = []
            popen = common.subprocess.Popen

            def track(*arguments, **settings):
                started.append(popen(*arguments, **settings))
                return started[-1]

            def trainer(*_):
                while not (root / "working/gpu.csv").read_text():
                    time.sleep(0.05)
                return finished

            self.addCleanup(lambda: [process.kill() for process in started])
            with (mock.patch.object(common, "INPUT", root / "input"), mock.patch.object(common, "OUTPUT", root / "working"),
                  mock.patch.object(common, "require_gpus", lambda: None), mock.patch.object(common.subprocess, "Popen", track),
                  mock.patch.object(common, "trainer", trainer),
                  mock.patch.dict(os.environ, PATH=f"{root / 'bin'}:{os.environ['PATH']}"),
                  contextlib.redirect_stdout(io.StringIO())):
                runpy.run_path(str(ROOT / "cloud/train.py"), init_globals={"job": job, "code": ROOT})
            self.assertEqual(json.loads((root / "working/receipt.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
