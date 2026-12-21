"""Version 2 trainer tests that update weights. Run `python tests/cloud_v2_train.py` on a cloud machine with two GPUs.

The Mac suite does not discover this file. It builds its own data, prints one PASSED or FAILED line at the end,
and exits with a nonzero status on any failure."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from storygpt import train
from storygpt.generate import load_model
from storygpt.model import Config, StoryGPT, summed_loss
from test_v2_train import write_data

DEVICE = torch.device("cuda", 0)
SMALL = ["--layers", "4", "--width", "128", "--heads", "4", "--hidden", "336"]
FULL = []  # the real model: its 400 MB checkpoints take long enough to write to be interrupted
RECIPE = ["--batch-rows", "8", "--micro-rows", "2", "--peak-lr", "1e-3", "--final-lr", "1e-4",
          "--warmup-steps", "5", "--eval-every", "8", "--log-every", "1"]
# Attention and matrix products are only repeatable bit for bit in deterministic mode.
DETERMINISTIC = "import torch\ntorch.use_deterministic_algorithms(True)\n"
OVERFLOW = """import functools
train.MAX_SKIPPED = 2
torch.amp.GradScaler = functools.partial(torch.amp.GradScaler, init_scale=2.0 ** 60)
"""
ONE_RANK_FAILS = """import os
step = train.training_step
calls = []
def failing(*arguments):
    calls.append(1)
    if os.environ["RANK"] == "1" and len(calls) == 3:
        raise OSError("planted failure")
    return step(*arguments)
train.training_step = failing
"""
RISING_LOSS = """evaluate = train.evaluate
calls = []
def rising(*arguments):
    calls.append(1)
    return evaluate(*arguments) | {"mean_loss": float(len(calls))}
train.evaluate = rising
"""


def make_optimizer(model):
    return torch.optim.AdamW(train.parameter_groups(model), lr=1e-3, betas=train.BETAS, eps=train.EPS, fused=True)


def small_model(seed=0):
    torch.manual_seed(seed)
    return StoryGPT(Config(layers=4, width=256, heads=4, hidden=672)).to(DEVICE)


def random_rows(count, seed=0):
    return torch.randint(1, 4096, (count, 513), generator=torch.Generator().manual_seed(seed)).to(DEVICE)


def fit(model, batches, steps, target=0.0):
    optimizer, scaler = make_optimizer(model), torch.amp.GradScaler("cuda")
    for step in range(steps):
        loss, *_ = train.training_step(model, optimizer, scaler, batches, 1e-3 * min(1, (step + 1) / 50))
        if loss < target:
            break
    return loss


ONE_RANK_IS_KILLED = ONE_RANK_FAILS.replace('raise OSError("planted failure")', "os.kill(os.getpid(), 9)")


class StepTests(unittest.TestCase):
    def test_overfits_one_batch(self):
        self.assertLess(fit(small_model(), random_rows(4).split(2), 2000, target=0.05), 0.05)

    def test_overflow_skips_the_update_then_recovers(self):
        model = small_model()
        optimizer, scaler = make_optimizer(model), torch.amp.GradScaler("cuda", init_scale=2.0 ** 40)
        batches, skips = random_rows(4).split(2), 0
        while True:
            before = [p.detach().clone() for p in model.parameters()]
            scale = scaler.get_scale()
            *_, skipped = train.training_step(model, optimizer, scaler, batches, 1e-3)
            same = all(map(torch.equal, before, model.parameters()))
            self.assertEqual(skipped, same)
            if not skipped:
                break
            skips += 1
            self.assertEqual(scaler.get_scale(), scale / 2)
            self.assertLess(skips, 40)
        self.assertGreater(skips, 0)
        self.assertEqual({int(state["step"]) for state in optimizer.state.values()}, {1})
        self.assertTrue(all(p.isfinite().all() for p in model.parameters()))

    def test_fp16_and_compiled_losses_agree_with_fp32(self):
        model, rows = small_model(), random_rows(4, seed=1)
        fit(model, random_rows(4).split(2), 150)  # trained weights, so the logits are far from zero

        def measure(half):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                loss, count = summed_loss(model, rows)
            (loss / count * 1024).backward()
            return (loss / count).item(), torch.cat([p.grad.flatten() / 1024 for p in model.parameters()])

        expected, gradient = measure(False)
        results = {"fp16": measure(True)}
        model.compile()
        results["compiled fp16"] = measure(True)
        results["compiled fp32"] = measure(False)
        for name, (loss, other) in results.items():
            with self.subTest(name):
                self.assertAlmostEqual(loss / expected, 1, delta=0.002)
                self.assertLess(((other - gradient).norm() / gradient.norm()).item(), 0.02)


class RunTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(self.kill, str(self.root))  # torchrun workers have their own session and outlive it
        write_data(self.root / "data", train_sizes=(60, 50))

    def command(self, out, gpus, flags, patch=DETERMINISTIC):
        """The documented launch command, or the same entry point behind a patch for repeatable or failing runs."""
        target = ["-m", "storygpt.train"]
        if patch:
            script = self.root / f"launch-{len(list(self.root.iterdir()))}.py"
            script.write_text(f"import torch\nfrom storygpt import train\n{patch}train.main()\n")
            target = [str(script)]
        launcher = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}"] if gpus > 1 else []
        return [sys.executable, *launcher, *target, "--data", str(self.root / "data"), "--out", str(out), *RECIPE, *flags]

    def start(self, *arguments, **settings):
        environment = os.environ | {"PYTHONPATH": str(ROOT), "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "1"}
        # A file, because a full pipe would block the trainer.
        self.log = self.root / f"log-{len(list(self.root.iterdir()))}.txt"
        with self.log.open("w") as stream:
            return subprocess.Popen(self.command(*arguments, **settings), cwd=ROOT, env=environment,
                                    stdout=stream, stderr=subprocess.STDOUT)

    def run_training(self, *arguments, succeeds=True, **settings):
        process = self.start(*arguments, **settings)
        try:
            code = process.wait(timeout=600)
        except subprocess.TimeoutExpired:
            self.kill(str(arguments[0]))
            process.wait()
            self.fail("The trainer hung:\n" + self.log.read_text()[-3000:])
        self.assertEqual(code == 0, succeeds, self.log.read_text()[-3000:])
        return self.log.read_text()

    def kill(self, marker):
        """Send SIGKILL to the launcher and every worker, which all carry the output path in their command line."""
        for entry in Path("/proc").iterdir():
            try:
                if entry.name.isdigit() and marker.encode() in (entry / "cmdline").read_bytes():
                    os.kill(int(entry.name), signal.SIGKILL)
            except OSError:
                pass  # the process ended first

    def wait_for(self, process, condition):
        deadline = time.monotonic() + 300
        while not condition():
            if process.poll() is not None or time.monotonic() > deadline:
                process.kill()
                self.fail("The trainer ended or stalled too early:\n" + self.log.read_text()[-3000:])

    def metrics(self, out):
        return json.loads((out / "metrics.json").read_text())

    def assert_same_run(self, first, second, step):
        states = [torch.load(out / f"checkpoints/checkpoint-{step:08d}.pt", weights_only=True) for out in (first, second)]
        self.assertGreater(len(states[0]["optimizer"]["state"]), 0)
        for key in ("model", "optimizer", "scaler", "step", "tokens", "history", "best_loss", "skipped_steps"):
            torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0, msg=lambda text: f"{key}: {text}")
        logs = [[{k: v for k, v in json.loads(line).items() if k != "tokens_per_second"}
                 for line in (out / "metrics.jsonl").read_text().splitlines()] for out in (first, second)]
        self.assertEqual(*logs)
        self.assertEqual([line["step"] for line in logs[0]], list(range(1, step + 1)))

    def test_stop_and_resume_equals_one_run(self):
        for gpus in (1, 2):
            with self.subTest(gpus=gpus):
                whole, parts = self.root / f"whole-{gpus}", self.root / f"parts-{gpus}"
                flags = [*SMALL, "--total-steps", "40"]
                self.run_training(whole, gpus, flags)
                self.run_training(parts, gpus, [*flags, "--stop-step", "20"])
                self.run_training(parts, gpus, [*flags, "--resume"])
                self.assert_same_run(whole, parts, 40)
                history = self.metrics(whole)["history"]
                self.assertLess(history[-1]["mean_loss"], history[0]["mean_loss"])

    def test_damaged_newest_checkpoint_falls_back(self):
        whole, parts = self.root / "whole", self.root / "parts"
        flags = [*SMALL, "--total-steps", "30"]
        self.run_training(whole, 1, flags)
        self.run_training(parts, 1, [*flags, "--stop-step", "10"])
        self.run_training(parts, 1, [*flags, "--stop-step", "20", "--resume"])
        with (parts / "checkpoints/checkpoint-00000020.pt").open("r+b") as stream:
            stream.truncate(100_000)
        log = self.run_training(parts, 1, [*flags, "--resume"])
        self.assertIn("damaged_checkpoint_skipped", log)
        self.assertIn("checkpoint-00000010.pt", log)
        self.assert_same_run(whole, parts, 30)

    def exported(self, *flags):
        """The flags that start from the exported model of a finished run."""
        self.run_training(self.root / "source", 1, flags)
        path = self.root / "source/model-last.pt"
        return ["--init", str(path), "--init-sha256", train.hash_path(path).read_text().split()[0]]

    def test_kill_during_a_checkpoint_write_then_resume(self):
        init = self.exported(*FULL, "--total-steps", "12", "--seed", "5")
        for gpus, start in ((1, []), (2, []), (1, init), (2, init)):
            with self.subTest(gpus=gpus, init=bool(start)):
                name = f"{gpus}-{len(start)}"
                whole, parts = self.root / f"whole-{name}", self.root / f"parts-{name}"
                flags = [*FULL, "--total-steps", "12", *start]
                self.run_training(whole, gpus, flags)
                process = self.start(parts, gpus, [*flags, "--checkpoint-seconds", "0"])
                partial = parts / "checkpoints/partial.tmp"

                def writing():
                    try:
                        # Smaller than a finished checkpoint, and larger than a hash file.
                        return list(parts.glob("checkpoints/checkpoint-*.sha256")) and 1_000_000 < partial.stat().st_size < 300_000_000
                    except OSError:
                        return False

                self.wait_for(process, writing)
                self.kill(str(parts))
                process.wait()
                self.assertTrue(partial.exists(), "The kill came after the write, so this run proved nothing")
                self.assertFalse((parts / "checkpoints/checkpoint-00000012.pt").exists())
                self.run_training(parts, gpus, [*flags, "--resume"])
                self.assert_same_run(whole, parts, 12)
                self.assertEqual([item["step"] for item in self.metrics(parts)["history"]], [0, 8, 12] if start else [8, 12])

    def test_init_starts_at_the_loss_of_the_exported_model(self):
        init = self.exported(*SMALL, "--total-steps", "40")
        manifest, _ = train.verify_data(self.root / "data", 4096)
        _, validation = train.open_data(self.root / "data", manifest)
        expected = train.evaluate(load_model(init[1], DEVICE, init[3]), validation, 2, DEVICE)["mean_loss"]
        self.assertLess(expected, self.metrics(self.root / "source")["history"][0]["mean_loss"])
        curves = {}
        for name, gpus, more in (("one", 1, []), ("two", 2, []), ("one compiled", 1, ["--compile"]),
                                 ("two compiled", 2, ["--compile"])):
            with self.subTest(name):
                self.run_training(self.root / name, gpus, [*SMALL, "--total-steps", "16", *init, *more], patch="")
                history = self.metrics(self.root / name)["history"]
                self.assertEqual([(item["step"], item["tokens"] > 0) for item in history], [(0, False), (8, True), (16, True)])
                self.assertAlmostEqual(history[0]["mean_loss"] / expected, 1, delta=0.002)
                lines = [json.loads(line) for line in (self.root / name / "metrics.jsonl").read_text().splitlines()]
                curves[name] = [line["loss"] for line in lines] + [item["mean_loss"] for item in history]
                for step, (value, other) in enumerate(zip(curves[name], curves["one"], strict=True)):
                    self.assertAlmostEqual(value / other, 1, delta=0.02, msg=f"entry {step}")

    def test_init_stays_the_best_model_while_the_loss_only_rises(self):
        init = self.exported(*SMALL, "--total-steps", "8")
        out = self.root / "out"
        self.run_training(out, 2, [*SMALL, "--total-steps", "16", *init], patch=RISING_LOSS)
        start, best, last = (torch.load(path, weights_only=True)
                             for path in (init[1], out / "model-best.pt", out / "model-last.pt"))
        self.assertEqual((best["step"], last["step"]), (0, 16))
        for name, value in start["weights"].items():
            self.assertTrue(torch.equal(best["weights"][name], value), name)
        self.assertFalse(torch.equal(last["weights"]["embed_tokens.weight"], start["weights"]["embed_tokens.weight"]))

    def test_resume_refuses_another_init(self):
        init, out = self.exported(*SMALL, "--total-steps", "8"), self.root / "out"
        flags = [*SMALL, "--total-steps", "16"]
        self.run_training(out, 2, [*flags, *init, "--stop-step", "4"])
        for start in ([*init[:3], "0" * 64], []):
            with self.subTest(init=bool(start)):
                log = self.run_training(out, 2, [*flags, *start, "--resume"], succeeds=False)
                self.assertRegex(log, "belongs to a different run.*init_sha256")

    def test_wall_clock_stop_then_resume(self):
        for gpus in (1, 2):
            with self.subTest(gpus=gpus):
                whole, parts = self.root / f"whole-{gpus}", self.root / f"parts-{gpus}"
                flags = [*SMALL, "--total-steps", "12"]
                self.run_training(whole, gpus, flags)
                self.run_training(parts, gpus, [*flags, "--wall-seconds", "0.001"])
                self.assertEqual((self.metrics(parts)["stop_reason"], self.metrics(parts)["steps"]), ("wall_time", 1))
                self.run_training(parts, gpus, [*flags, "--resume"])
                self.assert_same_run(whole, parts, 12)

    def test_sigterm_saves_and_stops(self):
        for gpus in (1, 2):
            with self.subTest(gpus=gpus):
                out = self.root / f"out-{gpus}"
                process = self.start(out, gpus, [*SMALL, "--total-steps", "1000000", "--eval-every", "1000000"], patch="")
                self.wait_for(process, (out / "metrics.jsonl").exists)
                process.send_signal(signal.SIGTERM)
                code = process.wait(timeout=90)
                if gpus == 1:  # torchrun reports its own signal as a failure
                    self.assertEqual(code, 0, self.log.read_text()[-3000:])
                metrics = self.metrics(out)
                self.assertEqual(metrics["stop_reason"], "sigterm")
                self.assertTrue(train.is_intact(out / f"checkpoints/checkpoint-{metrics['steps']:08d}.pt"))

    def test_two_gpus_and_compile_follow_the_same_curve(self):
        flags = [*SMALL, "--total-steps", "16"]
        runs = {"one": (1, flags), "two": (2, flags), "one compiled": (1, [*flags, "--compile"]),
                "two compiled": (2, [*flags, "--compile"])}
        curves, norms = {}, {}
        for name, (gpus, settings) in runs.items():
            self.run_training(self.root / name, gpus, settings, patch="")
            metrics = self.metrics(self.root / name)
            self.assertEqual(len(metrics["gpus"]), gpus)
            lines = [json.loads(line) for line in (self.root / name / "metrics.jsonl").read_text().splitlines()]
            curves[name] = [line["loss"] for line in lines] + [item["mean_loss"] for item in metrics["history"]]
            # AdamW hides a wrongly scaled gradient from the loss, so compare the norms too.
            norms[name] = [line["grad_norm"] for line in lines]
            self.assertEqual(lines[-1]["tokens"], metrics["tokens"])
        self.assertLess(curves["one"][15], curves["one"][0] - 0.5)
        for values, tolerance in ((curves, 0.02), (norms, 0.1)):
            for name, curve in values.items():
                for step, (value, expected) in enumerate(zip(curve, values["one"], strict=True)):
                    self.assertAlmostEqual(value / expected, 1, delta=tolerance, msg=f"{name}, entry {step}")

    def test_an_abort_ends_every_rank(self):
        for name, patch, message in (("overflow", OVERFLOW, "overflowed"), ("one rank", ONE_RANK_FAILS, "planted failure"),
                                     ("killed rank", ONE_RANK_IS_KILLED, "SIGKILL")):
            with self.subTest(name):
                began = time.monotonic()
                log = self.run_training(self.root / name, 2, [*SMALL, "--total-steps", "40"], patch=patch, succeeds=False)
                self.assertIn(message, log)
                self.assertLess(time.monotonic() - began, 180)


if __name__ == "__main__":
    if torch.cuda.device_count() < 2:
        sys.exit("CLOUD TESTS FAILED: this file needs two CUDA GPUs")
    result = unittest.main(verbosity=2, exit=False).result
    passed = result.wasSuccessful() and result.testsRun > 0 and not result.skipped
    print("CLOUD TESTS PASSED" if passed else "CLOUD TESTS FAILED", flush=True)
    sys.exit(not passed)
