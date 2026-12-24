"""Version 2 trainer checks for the Mac. Weights never change here: the update itself is tested on CUDA
by cloud_v2_train.py. Tests of the training loop replace the update with a stand-in that only reports a loss."""

import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from storygpt import train
from storygpt.generate import load_model
from storygpt.model import Config, StoryGPT, summed_loss

CPU = torch.device("cpu")
LOOPBACK = "lo0" if sys.platform == "darwin" else "lo"
TINY = Config(vocab_size=50, width=16, layers=2, heads=2, hidden=24)
TINY_FLAGS = ["--layers", "1", "--width", "16", "--heads", "2", "--hidden", "16"]
RUN_FLAGS = ["--total-steps", "8", "--batch-rows", "4", "--micro-rows", "2", "--peak-lr", "1e-3", "--final-lr", "1e-4",
             "--warmup-steps", "2", "--eval-every", "3", "--log-every", "1"]


def packed_rows(count, seed, full=False):
    """Rows of random tokens with tails of padding that differ a lot between rows."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(1, TINY.vocab_size, (count, 513)).astype("<u2")
    if not full:
        for row in rows:
            row[rng.integers(5, 514):] = 0
    return rows


def write_data(folder, train_sizes=(5, 4), seed=0):
    """A data folder in the documented layout."""
    folder.mkdir(parents=True)
    files = {f"train-{i}.bin": packed_rows(size, seed + i) for i, size in enumerate(train_sizes)}
    files |= {"val-tiny.bin": packed_rows(5, seed + 90), "val-simple.bin": packed_rows(3, seed + 91)}
    records = {}
    for name, rows in files.items():
        rows.tofile(folder / name)
        records[name] = {"rows": len(rows), "target_tokens": int((rows[:, 1:] != 0).sum()), "text_bytes": 1000}
    (folder / "tokenizer.json").write_text("{}")
    records["tokenizer.json"] = {}
    for name, record in records.items():
        record["sha256"] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"schema": "storygpt-data-v1", "files": records}))
    return files


def gradients(model, batches):
    model.zero_grad(set_to_none=True)
    result = train.backward(model, batches, torch.amp.GradScaler("cpu", enabled=False))
    return result, {name.removeprefix("module."): p.grad.clone() for name, p in model.named_parameters()}


def build(config=TINY):
    torch.manual_seed(0)
    return StoryGPT(config)


def ddp_worker(rank, folder):
    dist.init_process_group("gloo", init_method=f"file://{folder}/rendezvous", rank=rank, world_size=2)
    rows = torch.from_numpy(packed_rows(8, 3).astype(np.int64))
    rows[4:] *= torch.arange(513) < 9  # rank 1 has very few targets
    mine = rows[rank * 4:rank * 4 + 4]
    model = DistributedDataParallel(build())
    result, grads = gradients(model, list(mine.split(2)))
    sources = {"tiny": (packed_rows(5, 1), 1000), "simple": (packed_rows(2, 2), 400)}
    evaluation = train.evaluate(model.module, sources, 2, CPU)
    try:
        train.on_rank0(lambda: 1 / 0)
        shared = None
    except Exception as error:
        shared = str(error)
    torch.save({"result": result, "grads": grads, "evaluation": evaluation, "shared": shared}, f"{folder}/{rank}.pt")
    dist.destroy_process_group()


class ScheduleTests(unittest.TestCase):
    def test_edges_and_shape(self):
        rates = [train.lr_at(step, 100, 10, 1.0, 0.1) for step in range(100)]
        self.assertAlmostEqual(rates[0], 0.1)
        self.assertAlmostEqual(rates[4], 0.5)
        self.assertAlmostEqual(rates[9], 1.0)
        self.assertAlmostEqual(rates[99], 0.1)
        self.assertEqual(max(rates), 1.0)
        self.assertEqual(rates[:10], sorted(rates[:10]))
        self.assertEqual(rates[10:], sorted(rates[10:], reverse=True))
        # A third of the way down the cosine is at cos(60 degrees).
        self.assertAlmostEqual(train.lr_at(40, 101, 10, 1.0, 0.0), 0.75)

    def test_short_schedules_do_not_divide_by_zero(self):
        self.assertEqual([train.lr_at(s, 3, 2, 1.0, 0.1) for s in range(3)], [0.5, 1.0, 0.1])
        self.assertEqual(train.lr_at(0, 1, 0, 1.0, 0.1), 0.1)
        self.assertEqual([train.lr_at(s, 2, 0, 1.0, 0.1) for s in range(2)], [1.0, 0.1])


class RowTests(unittest.TestCase):
    def test_slices_cover_every_row_in_order_across_files_and_the_wrap(self):
        sizes, batch, world = [5, 4, 2], 4, 2
        flat = [(f, r) for f, size in enumerate(sizes) for r in range(size)]
        seen = []
        for step in range(11):
            slices = [train.select_rows(step, batch, rank, world, sizes) for rank in range(world)]
            self.assertEqual([len(s) for s in slices], [2, 2])
            joined = slices[0] + slices[1]
            self.assertEqual(len(set(joined)), batch)
            seen += joined
        self.assertEqual(seen, flat * 4)

    def test_batch_must_fit_the_data(self):
        with self.assertRaisesRegex(ValueError, "twice"):
            train.select_rows(0, 12, 0, 2, [5, 4, 2])


class DataTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name) / "data"

    def test_opens_every_pass_in_number_order(self):
        files = write_data(self.data, train_sizes=range(1, 13))
        manifest, digest = train.verify_data(self.data, TINY.vocab_size)
        self.assertEqual(digest, hashlib.sha256((self.data / "manifest.json").read_bytes()).hexdigest())
        passes, validation = train.open_data(self.data, manifest)
        self.assertEqual([len(p) for p in passes], list(range(1, 13)))
        np.testing.assert_array_equal(passes[10], files["train-10.bin"])
        np.testing.assert_array_equal(validation["tiny"][0], files["val-tiny.bin"])
        self.assertEqual(list(validation), ["tiny", "simple"])
        self.assertEqual(validation["simple"][1], 1000)

    def test_refuses_damaged_data(self):
        def change(**fields):
            def apply(manifest):
                manifest["files"]["train-1.bin"] |= fields
            return apply

        def flip(_):
            payload = bytearray((self.data / "train-1.bin").read_bytes())
            payload[7] ^= 1
            (self.data / "train-1.bin").write_bytes(payload)

        cases = {"SHA-256": flip, "rows": change(rows=3), "target": change(target_tokens=1),
                 "missing": lambda _: (self.data / "val-simple.bin").unlink(),
                 "train files": lambda m: m["files"].pop("train-0.bin"),
                 "val-tiny.bin": lambda m: m["files"].pop("val-tiny.bin"),
                 "schema": lambda m: m.update(schema="other")}
        for message, damage in cases.items():
            with self.subTest(message), TemporaryDirectory() as folder:
                self.data = Path(folder) / "data"
                write_data(self.data)
                manifest = json.loads((self.data / "manifest.json").read_text())
                damage(manifest)
                (self.data / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, message):
                    train.verify_data(self.data, TINY.vocab_size)

    def test_refuses_tokens_outside_the_vocabulary(self):
        write_data(self.data)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            train.verify_data(self.data, 20)


class GradientTests(unittest.TestCase):
    def test_micro_batches_give_the_gradient_of_the_mean_over_all_targets(self):
        rows = torch.from_numpy(packed_rows(8, 3).astype(np.int64))
        model = build()
        loss, count = summed_loss(model, rows)
        (loss / count).backward()
        expected = {name: p.grad.clone() for name, p in model.named_parameters()}
        for size in (8, 4, 2, 1):
            (mean, targets), grads = gradients(model, list(rows.split(size)))
            self.assertEqual(targets, int((rows[:, 1:] != 0).sum()))
            self.assertAlmostEqual(mean, loss.item() / targets, places=5)
            for name, value in expected.items():
                torch.testing.assert_close(grads[name], value, atol=1e-6, rtol=1e-4, msg=name)

    def test_a_step_without_targets_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "target"):
            gradients(build(), [torch.zeros(2, 513, dtype=torch.long)])

    def test_two_processes_equal_one(self):
        with TemporaryDirectory() as folder, mock.patch.dict(os.environ, GLOO_SOCKET_IFNAME=LOOPBACK):
            torch.multiprocessing.spawn(ddp_worker, (folder,), nprocs=2)
            ranks = [torch.load(f"{folder}/{rank}.pt") for rank in range(2)]
        rows = torch.from_numpy(packed_rows(8, 3).astype(np.int64))
        rows[4:] *= torch.arange(513) < 9
        (mean, targets), expected = gradients(build(), [rows])
        for rank in ranks:
            self.assertEqual(rank["result"][1], targets)
            self.assertAlmostEqual(rank["result"][0], mean, places=5)
            for name, value in expected.items():
                torch.testing.assert_close(rank["grads"][name], value, atol=1e-6, rtol=1e-4, msg=name)
        sources = {"tiny": (packed_rows(5, 1), 1000), "simple": (packed_rows(2, 2), 400)}
        alone = train.evaluate(build(), sources, 2, CPU)
        self.assertEqual(ranks[0]["evaluation"], ranks[1]["evaluation"])
        self.assertAlmostEqual(ranks[0]["evaluation"]["mean_loss"], alone["mean_loss"], places=5)
        for name in sources:
            self.assertAlmostEqual(ranks[0]["evaluation"][name]["bits_per_byte"] / alone[name]["bits_per_byte"], 1, places=5)
        self.assertEqual([r["shared"] for r in ranks], ["division by zero", "ZeroDivisionError: division by zero"])

    def test_decay_covers_matrices_only_and_every_weight_once(self):
        model = build()
        decayed, plain = train.parameter_groups(model)
        self.assertEqual((decayed["weight_decay"], plain["weight_decay"]), (0.1, 0.0))
        self.assertIn(id(model.embed_tokens.weight), {id(p) for p in decayed["params"]})
        self.assertEqual({p.ndim for p in decayed["params"]}, {2})
        self.assertEqual({p.ndim for p in plain["params"]}, {1})
        self.assertEqual(sorted(map(id, decayed["params"] + plain["params"])), sorted(map(id, model.parameters())))


class EvaluationTests(unittest.TestCase):
    def test_reports_the_whole_set_and_restores_train_mode(self):
        model = build()
        tiny, simple = packed_rows(5, 1), packed_rows(2, 2)
        result = train.evaluate(model, {"tiny": (tiny, 1000), "simple": (simple, 400)}, 2, CPU)
        self.assertTrue(model.training)
        means = []
        for name, rows, text_bytes in (("tiny", tiny, 1000), ("simple", simple, 400)):
            with torch.no_grad():
                loss, count = summed_loss(model, torch.from_numpy(rows.astype(np.int64)))
            self.assertAlmostEqual(result[name]["nats_per_token"], loss.item() / int(count), places=5)
            self.assertAlmostEqual(result[name]["bits_per_byte"], loss.item() / text_bytes / math.log(2), places=3)
            means.append(loss.item() / int(count))
        self.assertAlmostEqual(result["mean_loss"], sum(means) / 2, places=5)

    def test_non_finite_loss_aborts(self):
        model = build()
        with torch.no_grad():
            model.norm.weight[0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "validation loss"):
            train.evaluate(model, {"tiny": (packed_rows(2, 1), 10), "simple": (packed_rows(2, 1), 10)}, 2, CPU)


class HealthTests(unittest.TestCase):
    def test_limits(self):
        train.check_health(25, 1.0)
        with self.assertRaisesRegex(RuntimeError, "26"):
            train.check_health(26, 1024.0)
        with self.assertRaisesRegex(RuntimeError, "scale"):
            train.check_health(1, 0.5)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def save(self, *steps):
        for step in steps:
            train.save_checkpoint(self.out, {"step": step, "weights": torch.full((1000,), float(step))})

    def newest(self):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            path = train.newest_checkpoint(self.out)
        return torch.load(path, weights_only=True)["step"], printed.getvalue()

    def test_keeps_the_newest_two(self):
        self.save(5, 10, 100)
        self.assertEqual(sorted(p.name for p in self.out.glob("*.pt")),
                         ["checkpoint-00000010.pt", "checkpoint-00000100.pt"])
        self.assertEqual(len(list(self.out.iterdir())), 4)
        self.assertEqual(self.newest(), (100, ""))

    def test_torn_newest_file_falls_back_and_is_reported(self):
        for damage in ("short", "flipped", "no hash"):
            with self.subTest(damage), TemporaryDirectory() as folder:
                self.out = Path(folder)
                self.save(10, 20)
                path = self.out / "checkpoint-00000020.pt"
                payload = bytearray(path.read_bytes())
                if damage == "short":
                    path.write_bytes(payload[:-100])
                elif damage == "flipped":
                    payload[len(payload) // 2] ^= 1
                    path.write_bytes(payload)
                else:
                    (self.out / "checkpoint-00000020.pt.sha256").unlink()
                step, printed = self.newest()
                self.assertEqual(step, 10)
                self.assertIn("checkpoint-00000020.pt", printed)
                # The damaged file must not count as one of the two that are kept.
                self.save(15)
                self.assertEqual(sorted(p.name for p in self.out.glob("*.pt")),
                                 ["checkpoint-00000010.pt", "checkpoint-00000015.pt"])

    def test_no_usable_checkpoint_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "No valid checkpoint"):
            self.newest()

    def test_kill_during_a_write_leaves_an_older_valid_checkpoint(self):
        code = ("import sys, torch; from pathlib import Path; from storygpt.train import save_checkpoint\n"
                "weights = torch.rand(10_000_000)\n"
                "for step in range(1, 1000): save_checkpoint(Path(sys.argv[1]), {'step': step, 'weights': weights})")
        with subprocess.Popen([sys.executable, "-c", code, str(self.out)], cwd=ROOT) as process:
            deadline = time.monotonic() + 30
            partial = self.out / "partial.tmp"
            try:
                while not (len(list(self.out.glob("*.sha256"))) >= 2 and partial.exists()):
                    self.assertLess(time.monotonic(), deadline)
                    self.assertIsNone(process.poll())
            finally:
                process.kill()
        self.assertGreater(self.newest()[0], 0)

    def test_recipe_mismatch_names_the_difference(self):
        saved = {"data": "a", "config": {"width": 16}, "peak_lr": 0.1, "batch_rows": 8}
        train.check_recipe(saved, dict(saved))
        for key, value in (("data", "b"), ("config", {"width": 32}), ("peak_lr", 0.2), ("batch_rows", 16)):
            with self.subTest(key), self.assertRaisesRegex(ValueError, key):
                train.check_recipe(saved, saved | {key: value})
        with self.assertRaisesRegex(ValueError, "peak_lr"):
            train.check_recipe({k: v for k, v in saved.items() if k != "peak_lr"}, saved)


def stand_in_update(model, optimizer, scaler, batches, rate, documents=False):
    """Report a loss that depends on the rows of every rank and on the rate, and change nothing."""
    total, targets = train.combine([sum(int(rows.sum()) for rows in batches),
                                    sum(int((rows[:, 1:] != 0).sum()) for rows in batches)], CPU)
    return total * rate, int(targets), 1.0, False


@contextlib.contextmanager
def without_cuda(update):
    """Let the training loop run on the Mac with a stand-in for the weight update."""
    with (mock.patch("torch.cuda.is_available", return_value=True),
          mock.patch("torch.cuda.get_device_name", return_value="no GPU"),
          mock.patch.object(train, "DistributedDataParallel", lambda model, **_: model),
          mock.patch.object(train, "training_step", update),
          contextlib.redirect_stdout(io.StringIO()) as printed):
        yield printed


def loop_worker(rank, folder, flags):
    """Two ranks run the loop. Only rank 1 is told to stop, at step 5. Then both resume."""
    dist.init_process_group("gloo", init_method=f"file://{folder}/loop-rendezvous", rank=rank, world_size=2)
    calls = []

    def update(*arguments):
        calls.append(1)
        if rank == 1 and len(calls) == 5:
            os.kill(os.getpid(), signal.SIGTERM)
        return stand_in_update(*arguments)

    with without_cuda(update), mock.patch.dict(os.environ, WORLD_SIZE="2"):
        train.train(train.parse_args(flags), CPU)
        stopped = len(calls)
        train.train(train.parse_args([*flags, "--resume"]), CPU)
    Path(folder, f"calls-{rank}.json").write_text(json.dumps([stopped, len(calls)]))
    dist.destroy_process_group()


class LoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "data"
        write_data(self.data)
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))

    def run_training(self, out, *flags, update=stand_in_update):
        with without_cuda(update) as printed:
            train.train(train.parse_args(self.flags(out) + list(flags)), CPU)
        return printed.getvalue()

    def flags(self, out):
        return ["--data", str(self.data), "--out", str(out), *RUN_FLAGS, *TINY_FLAGS]

    def lines(self, out):
        rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        return [{k: v for k, v in row.items() if k != "tokens_per_second"} for row in rows]

    def metrics(self, out):
        return json.loads((out / "metrics.json").read_text())

    def test_full_run_leaves_every_documented_file(self):
        out = self.root / "full"
        self.run_training(out)
        lines, metrics = self.lines(out), self.metrics(out)
        self.assertEqual([row["step"] for row in lines], list(range(1, 9)))
        self.assertLessEqual({"loss", "grad_norm", "rate", "scale", "tokens"}, lines[0].keys())
        self.assertEqual([row["step"] for row in metrics["history"]], [3, 6, 8])
        self.assertEqual((metrics["stop_reason"], metrics["steps"]), ("completed", 8))
        self.assertEqual(metrics["tokens"], lines[-1]["tokens"])
        self.assertEqual(set(metrics["seconds"]), {"training", "validation", "checkpoint"})
        for name in ("model-best.pt", "model-last.pt"):
            digest = (out / f"{name}.sha256").read_text().split()[0]
            model = load_model(out / name, "cpu", digest)
            self.assertEqual(model.info["tokenizer_sha256"], hashlib.sha256(b"{}").hexdigest())
        self.assertEqual(model.info["step"], 8)
        self.assertEqual(model.info["validation"], metrics["history"][-1])
        self.assertEqual({v.dtype for v in torch.load(out / name, weights_only=True)["weights"].values()}, {torch.float16})

    def test_stop_and_resume_equals_one_run(self):
        whole, parts = self.root / "whole", self.root / "parts"
        self.run_training(whole)
        self.run_training(parts, "--stop-step", "4")
        self.assertEqual((self.metrics(parts)["stop_reason"], self.metrics(parts)["steps"]), ("stop_step", 4))
        self.assertTrue((parts / "checkpoints/checkpoint-00000004.pt").exists())
        # A run that died after step 5 leaves one line that the resumed run writes again, and half of another.
        with (parts / "metrics.jsonl").open("a") as stream:
            stream.write('{"step": 5, "loss": 99.0}\n{"step": 6, "lo')
        self.run_training(parts, "--resume")
        self.assertEqual(self.lines(parts), self.lines(whole))
        self.assertEqual(self.metrics(parts)["history"], self.metrics(whole)["history"])
        self.assertEqual(self.metrics(parts)["stop_reason"], "completed")

    def test_resume_restores_weights_optimizer_and_scaler(self):
        out = self.root / "run"
        seen = []

        def remember(model, optimizer, scaler, *rest):
            seen.append(({k: v.clone() for k, v in model.state_dict().items()}, optimizer.state_dict(), scaler.state_dict()))
            return stand_in_update(model, optimizer, scaler, *rest)

        self.run_training(out, "--stop-step", "2")
        path = out / "checkpoints/checkpoint-00000002.pt"
        state = torch.load(path, weights_only=True)
        # Values that a fresh start could never have.
        state["model"] = {k: v + 1 for k, v in state["model"].items()}
        shapes = [p.shape for p in state["model"].values()]
        order = [i for group in state["optimizer"]["param_groups"] for i in group["params"]]
        self.assertEqual(len(order), len(shapes))
        model = StoryGPT(Config(width=16, layers=1, heads=2, hidden=16))
        grouped = [p for group in train.parameter_groups(model) for p in group["params"]]
        state["optimizer"]["state"] = {i: {"step": torch.tensor(2.0), "exp_avg": torch.full_like(p, 0.5),
                                          "exp_avg_sq": torch.full_like(p, 0.25)} for i, p in zip(order, grouped)}
        state["scaler"]["scale"] = 2048.0
        train.save_checkpoint(out / "checkpoints", state)
        self.run_training(out, "--resume", update=remember)
        weights, optimizer, scaler = seen[0]
        for name, value in state["model"].items():
            torch.testing.assert_close(weights[name], value, atol=0, rtol=0)
        for index, values in state["optimizer"]["state"].items():
            for key, value in values.items():
                torch.testing.assert_close(optimizer["state"][index][key], value, atol=0, rtol=0)
        self.assertEqual(scaler["scale"], 2048.0)

    def test_wall_clock_and_sigterm_stop_cleanly_and_can_resume(self):
        def terminate(*arguments):
            os.kill(os.getpid(), signal.SIGTERM)
            return stand_in_update(*arguments)

        for reason, flags, update in (("wall_time", ["--wall-seconds", "0.001"], stand_in_update),
                                      ("sigterm", [], terminate)):
            with self.subTest(reason):
                out = self.root / reason
                self.run_training(out, *flags, update=update)
                self.assertEqual((self.metrics(out)["stop_reason"], self.metrics(out)["steps"]), (reason, 1))
                self.assertTrue((out / "checkpoints/checkpoint-00000001.pt").exists())
                self.assertEqual(torch.load(out / "model-last.pt", weights_only=True)["step"], 1)
                self.run_training(out, "--resume")
                self.assertEqual([row["step"] for row in self.lines(out)], list(range(1, 9)))
                self.assertEqual([row["step"] for row in self.metrics(out)["history"]], [3, 6, 8])

    def test_two_ranks_stop_together_and_match_one_rank(self):
        one, two = self.root / "one", self.root / "two"
        self.run_training(one)
        with mock.patch.dict(os.environ, GLOO_SOCKET_IFNAME=LOOPBACK):
            torch.multiprocessing.spawn(loop_worker, (str(self.root), self.flags(two)), nprocs=2)
        self.assertEqual([json.loads((self.root / f"calls-{r}.json").read_text()) for r in range(2)], [[5, 8]] * 2)
        self.assertEqual(self.lines(two), self.lines(one))
        for mine, other in zip(self.metrics(two)["history"], self.metrics(one)["history"], strict=True):
            self.assertAlmostEqual(mine["mean_loss"], other["mean_loss"], places=5)
        self.assertEqual(len(self.metrics(two)["gpus"]), 2)

    def test_resume_refuses_another_recipe_or_other_data(self):
        out = self.root / "run"
        self.run_training(out, "--stop-step", "1")
        for flags, name in ((["--peak-lr", "2e-3"], "peak_lr"), (["--width", "32"], "config"),
                            (["--total-steps", "9"], "total_steps"), (["--seed", "5"], "seed")):
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                self.run_training(out, "--resume", *flags)
        self.data = self.root / "other"
        write_data(self.data, seed=50)
        with self.assertRaisesRegex(ValueError, "data"):
            self.run_training(out, "--resume")

    def test_fresh_start_refuses_a_used_folder(self):
        out = self.root / "run"
        self.run_training(out, "--stop-step", "1")
        with self.assertRaisesRegex(ValueError, "--resume"):
            self.run_training(out)

    def test_best_export_follows_the_lowest_validation_loss(self):
        losses = iter([3.0, 2.0, 2.5])
        out = self.root / "run"
        with mock.patch.object(train, "evaluate", lambda *_: {"mean_loss": next(losses)}):
            self.run_training(out)
        self.assertEqual(torch.load(out / "model-best.pt", weights_only=True)["step"], 6)
        self.assertEqual(torch.load(out / "model-last.pt", weights_only=True)["step"], 8)

    def exported(self):
        """The flags that start from an exported model, whose weights no run of these tests would draw by itself."""
        self.run_training(self.root / "source", "--seed", "5")
        path = self.root / "source/model-last.pt"
        return ["--init", str(path), "--init-sha256", hashlib.sha256(path.read_bytes()).hexdigest()]

    def test_init_starts_a_new_run_from_the_exported_weights_and_measures_them_first(self):
        init, out, seen = self.exported(), self.root / "run", []

        def remember(model, optimizer, scaler, batches, rate, documents=False):
            seen.append(({k: v.clone() for k, v in model.state_dict().items()}, len(optimizer.state), rate))
            return stand_in_update(model, optimizer, scaler, batches, rate)

        self.run_training(out, *init, update=remember)
        weights, moments, rate = seen[0]
        saved = torch.load(init[1], weights_only=True)
        for name, value in saved["weights"].items():
            torch.testing.assert_close(weights[name], value.float(), atol=0, rtol=0)
        self.assertEqual((len(seen), moments, rate), (8, 0, 5e-4))
        metrics = self.metrics(out)
        self.assertEqual([(row["step"], row["tokens"] > 0) for row in metrics["history"]],
                         [(0, False), (3, True), (6, True), (8, True)])
        self.assertAlmostEqual(metrics["history"][0]["mean_loss"], saved["validation"]["mean_loss"], places=4)
        self.assertEqual([row["step"] for row in self.lines(out)], list(range(1, 9)))

    def test_init_stays_the_best_model_until_a_lower_loss(self):
        init = self.exported()
        # Measured after steps 0, 3, 4, 6 and 8. The one at the early stop is for model-last only.
        for losses, best in (([1.0, 3.0, 0.5, 2.0, 1.0], 0), ([3.0, 2.0, 0.5, 1.0, 2.5], 6)):
            with self.subTest(best=best):
                out, values = self.root / f"best-{best}", iter(losses)
                with mock.patch.object(train, "evaluate", lambda *_: {"mean_loss": next(values)}):
                    self.run_training(out, *init, "--stop-step", "4")
                    self.run_training(out, *init, "--resume")
                exported = torch.load(out / "model-best.pt", weights_only=True)
                self.assertEqual((exported["step"], exported["validation"]["mean_loss"]), (best, 1.0))
                self.assertEqual(self.metrics(out)["best_loss"], 1.0)
                for name, value in torch.load(init[1], weights_only=True)["weights"].items():
                    torch.testing.assert_close(exported["weights"][name], value, atol=0, rtol=0)

    def test_resume_after_init_uses_the_checkpoint_and_the_same_init_hash(self):
        init, whole, parts, seen = self.exported(), self.root / "whole", self.root / "parts", []

        def remember(model, *rest):
            seen.append(model.norm.weight.clone())
            return stand_in_update(model, *rest)

        self.run_training(whole, *init)
        self.run_training(parts, *init, "--stop-step", "4")
        for flags in (["--init", init[1], "--init-sha256", "0" * 64], []):
            with self.subTest(flags), self.assertRaisesRegex(ValueError, "init_sha256"):
                self.run_training(parts, *flags, "--resume")
        Path(init[1]).unlink()
        self.run_training(parts, *init, "--resume")
        self.assertEqual(self.lines(parts), self.lines(whole))
        self.assertEqual(self.metrics(parts)["history"], self.metrics(whole)["history"])

        plain = self.root / "plain"
        self.run_training(plain, "--stop-step", "2")
        with self.assertRaisesRegex(ValueError, "init_sha256"):
            self.run_training(plain, *init, "--resume")

        # Weights that the init file never had.
        self.run_training(self.root / "marked", "--stop-step", "2")
        path = self.root / "marked/checkpoints/checkpoint-00000002.pt"
        state = torch.load(path, weights_only=True)
        state["model"]["norm.weight"] += 1
        state["recipe"]["init_sha256"] = init[3]
        train.save_checkpoint(path.parent, state)
        self.run_training(self.root / "marked", *init, "--resume", update=remember)
        torch.testing.assert_close(seen[0], state["model"]["norm.weight"], atol=0, rtol=0)

    def test_init_refuses_a_model_that_does_not_fit_the_run(self):
        init, out = self.exported(), self.root / "run"
        saved = torch.load(init[1], weights_only=True)
        saved["tokenizer_sha256"] = "0" * 64
        other = self.root / "other.pt"
        torch.save(saved, other)
        for message, flags in (("SHA-256", [*init[:3], "0" * 64]), ("config", [*init, "--hidden", "32"]),
                               ("tokenizer", ["--init", str(other), "--init-sha256",
                                              hashlib.sha256(other.read_bytes()).hexdigest()])):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.run_training(out, *flags)
            self.assertFalse(out.exists())

    def test_init_and_its_hash_are_only_valid_together(self):
        for flags in (["--init", "model.pt"], ["--init-sha256", "0" * 64]):
            with (self.subTest(flags), contextlib.redirect_stderr(io.StringIO()) as printed,
                  self.assertRaises(SystemExit)):
                self.run_training(self.root / "run", *flags)
            self.assertIn("must be used together", printed.getvalue())

    def test_two_ranks_start_from_the_same_init(self):
        init, one, two = self.exported(), self.root / "one", self.root / "two"
        self.run_training(one, *init)
        with mock.patch.dict(os.environ, GLOO_SOCKET_IFNAME=LOOPBACK):
            torch.multiprocessing.spawn(loop_worker, (str(self.root), self.flags(two) + init), nprocs=2)
        self.assertEqual(self.lines(two), self.lines(one))
        for mine, other in zip(self.metrics(two)["history"], self.metrics(one)["history"], strict=True):
            self.assertEqual(mine["step"], other["step"])
            self.assertAlmostEqual(mine["mean_loss"], other["mean_loss"], places=5)

    def test_skipped_steps_are_counted_and_too_many_abort(self):
        def skipping(*arguments):
            return *stand_in_update(*arguments)[:2], math.inf, True

        out = self.root / "run"
        self.run_training(out, update=skipping)
        self.assertEqual(self.metrics(out)["skipped_steps"], 8)
        self.assertIsNone(self.lines(out)[0]["grad_norm"])
        with self.assertRaisesRegex(RuntimeError, "26"):
            self.run_training(self.root / "long", "--total-steps", "40", update=skipping)

    def test_bad_settings_are_refused(self):
        for flags in (["--batch-rows", "5"], ["--warmup-steps", "8"], ["--total-steps", "0"], ["--micro-rows", "0"],
                      ["--peak-lr", "nan"], ["--final-lr", "1"]):
            with self.subTest(flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_training(self.root / "run", *flags)

    @unittest.skipIf(torch.cuda.is_available(), "needs a machine without CUDA")
    def test_refuses_to_run_without_cuda(self):
        out = self.root / "never"
        result = subprocess.run([sys.executable, "-m", "storygpt.train", "--data", self.data, "--out", out, *RUN_FLAGS,
                                 *TINY_FLAGS], cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CUDA", result.stderr)
        self.assertFalse(out.exists())
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            train.training_step(None, None, None, [torch.zeros(1, 513)], 0.1)


if __name__ == "__main__":
    unittest.main()
