"""Each test here kills a planted bug that every earlier test missed. No optimizer step runs: the stand-ins only record."""

from collections import Counter
import contextlib
import csv
import io
import json
from pathlib import Path
import random
import re
import runpy
import signal
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from cloud import common, render
from storygpt import data, review, train
from storygpt.checks import choose, constraints_from_request, is_severely_repetitive
from storygpt.generate import Sampler, generate
from storygpt.model import Config
from storygpt.names import MALE
from storygpt.requests import HELD_OUT_OPENERS, _find_character, build_example
import test_v2_data
from test_v2_generate import END, FakeTokenizer, ScriptedModel
from test_v2_requests import STORIES, bad_grammar, false_claims, make_story
from test_v2_train import (CPU, RUN_FLAGS, TINY_FLAGS, build, packed_rows, stand_in_update, without_cuda,
                           write_data)


class Recorder:
    """Optimizer and loss scaler in one. `step` writes down the gradient and the rate, and leaves the weights alone."""

    def __init__(self, parameter, scales):
        self.parameter, self.scales, self.seen = parameter, list(scales), []
        self.param_groups = [{"params": [parameter], "lr": None}]

    def zero_grad(self, **_):
        self.parameter.grad = None

    def get_scale(self):
        return self.scales[0]

    def scale(self, loss):
        return loss * self.scales[0]

    def unscale_(self, _):
        self.parameter.grad /= self.scales[0]

    def step(self, _):
        self.seen.append((self.parameter.grad.tolist(), self.param_groups[0]["lr"]))

    def update(self):
        self.scales.pop(0)


class StepTests(unittest.TestCase):
    def test_one_update_is_cleared_scaled_unscaled_clipped_and_given_its_rate(self):
        model = torch.nn.Linear(2, 1, bias=False)
        both = Recorder(model.weight, [1024.0, 2048.0, 1024.0])
        batches = [types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))]

        def backward(model, _, scaler, documents=False):
            scaler.scale((model.weight * torch.tensor([[3.0, 4.0]])).sum()).backward()
            return 0.0, 1

        with mock.patch.object(train, "backward", backward):
            results = [train.training_step(model, both, both, batches, rate) for rate in (0.1, 0.2)]
        for (gradient, rate), expected in zip(both.seen, (0.1, 0.2), strict=True):
            torch.testing.assert_close(torch.tensor(gradient), torch.tensor([[0.6, 0.8]]))
            self.assertEqual(rate, expected)
        self.assertEqual([norm for _, _, norm, _ in results], [5.0, 5.0])
        self.assertEqual([skipped for *_, skipped in results], [False, True])  # the scale grew, then fell
        self.assertEqual(train.BETAS, (0.9, 0.95))

    def test_the_loss_is_scaled_before_the_gradient(self):
        rows, gradients = torch.from_numpy(packed_rows(2, 0).astype("int64")), []
        for scale in (1.0, 1024.0):
            model = build()
            train.backward(model, [rows], types.SimpleNamespace(scale=lambda loss: loss * scale))
            gradients.append(model.norm.weight.grad / scale)
        torch.testing.assert_close(*gradients)

    def test_the_default_model_is_the_documented_one(self):
        self.assertEqual(vars(Config()), {"vocab_size": 4096, "context": 512, "width": 512, "layers": 10, "heads": 8,
                                          "hidden": 1344, "rope_theta": 10000.0, "norm_eps": 1e-6,
                                          "kv_heads": None, "tied": True})


class LoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        write_data(self.root / "data")
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))

    def run_training(self, *flags, update=stand_in_update):
        arguments = ["--data", str(self.root / "data"), "--out", str(self.root / "out"), *RUN_FLAGS, *TINY_FLAGS, *flags]
        with without_cuda(update):
            train.train(train.parse_args(arguments), CPU)
        return json.loads((self.root / "out/metrics.json").read_text())

    def test_the_wall_clock_starts_again_in_a_resumed_session(self):
        self.run_training("--stop-step", "2")
        folder = self.root / "out/checkpoints"
        state = torch.load(folder / "checkpoint-00000002.pt", weights_only=True)
        train.save_checkpoint(folder, state | {"elapsed_seconds": 30_000.0})
        metrics = self.run_training("--resume", "--wall-seconds", "20000")
        self.assertEqual(metrics["stop_reason"], "completed")
        self.assertGreater(metrics["elapsed_seconds"], 30_000)

    def test_overflows_with_good_steps_between_them_never_stop_the_run(self):
        calls = []

        def every_other(*arguments):
            calls.append(1)
            return *stand_in_update(*arguments)[:3], len(calls) % 2 == 1

        metrics = self.run_training("--total-steps", "60", "--eval-every", "60", update=every_other)
        self.assertEqual((metrics["stop_reason"], metrics["skipped_steps"]), ("completed", 30))

    def test_the_first_token_past_the_vocabulary_is_refused(self):
        largest = max(int(rows.max()) for rows in write_data(self.root / "other").values())
        train.verify_data(self.root / "other", largest + 1)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            train.verify_data(self.root / "other", largest)


class StoryTests(unittest.TestCase):
    def test_only_the_sample_that_ended_counts_as_finished(self):
        model = ScriptedModel([[10, END], [20]])
        results = generate(model, FakeTokenizer(), None, Sampler(0), seed=0, samples=2, max_new_tokens=4)
        self.assertEqual([result.stop_reason for result in results], ["end", "length"])

    def test_one_sentence_three_times_is_severe_in_a_long_story(self):
        story = make_story() + " He ran to the hill." * 2
        self.assertFalse(is_severely_repetitive(story))
        self.assertTrue(is_severely_repetitive(story + " He ran to the hill."))
        self.assertFalse(is_severely_repetitive(story + " He ran home." * 3))  # too short to count

    def test_a_quarter_of_the_five_word_runs_may_repeat(self):
        self.assertFalse(is_severely_repetitive("a b c a b c a b"))   # 1 of 4
        self.assertTrue(is_severely_repetitive("a b c a b c a b c"))  # 2 of 5

    def test_the_training_filter_drops_a_sentence_used_four_times(self):
        story = data.clean_story(test_v2_data.make_story(random.Random(1)))[0]
        self.assertEqual([data.clean_story(story + " He ran home." * times)[1] for times in (3, 4)], [None, "repetition"])


class ReviewTests(unittest.TestCase):
    def test_first_and_chosen_attempts_never_mix_and_the_order_hides_them(self):
        checks = ("finished", "word_budget_met", "terms_met", "paragraph_count_met", "automatic_pass", "severe_repetition")
        attempts = [{"text": text} | dict.fromkeys(checks, text == "chosen") for text in ("first", "chosen", "unused")]
        rows = [{"id": number, "request": "r"} for number in range(9)]
        results = [{"id": number, "stratum": "a", "chosen": 1, "attempts": attempts} for number in range(9)]
        summary = review.summarize(results)
        self.assertEqual([summary[arm]["automatic_pass"] for arm in ("single_attempt", "system")], [0, 9])
        with TemporaryDirectory() as folder:
            out = Path(folder) / "out"
            hashes = review.export_blind(out, rows, results, [], seed=1)
            self.assertEqual(hashes, {name: common.digest(out / name) for name in ("blind.csv", "key.json")})
            key = json.loads((out / "key.json").read_text())
            with (out / "blind.csv").open(newline="") as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual({(key[row["item"]]["arm"], row["story"]) for row in table}, {("single", "first"), ("system", "chosen")})
            self.assertNotEqual([item["arm"] for item in key.values()], ["single", "system"] * 9)
            with (out / "scores.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, table[0])
                writer.writeheader()
                writer.writerows(row | {"adherence": 2, "resolution": 2, "severe_repetition": 0} for row in table)
            outcome = review.score([out / "scores.csv"] * 2, key, results)
        self.assertEqual((outcome["single_attempt"], outcome["system"]), (0, 9))

    def test_ids_and_seeds_must_each_be_unique(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "requests.json"
            for second in ({"id": 1, "seed": 2}, {"id": 2, "seed": 1}):
                path.write_text(json.dumps([{"id": 1, "seed": 1}, second]))
                with self.subTest(second), self.assertRaisesRegex(ValueError, "unique"):
                    review.load_requests(path, common.digest(path))


class RequestReadingTests(unittest.TestCase):
    def test_less_common_wording(self):
        for request, name, expected in (
            ('Use "moon" thrice.', "exact_term_counts", {"moon": 3}), ("Use the word moon twice.", "exact_term_counts", {"moon": 2}),
            ('Use "moon" exactly a single time.', "exact_term_counts", {"moon": 1}),
            ('Use exactly twice "moon" and then "sun".', "exact_term_counts", {"moon": 2}),
            ('Use "ox".', "required_terms", ["ox"]), ("at least 80 words", "word_max", 200), ("under 300 words", "word_min", 100),
        ):
            self.assertEqual(constraints_from_request(request)[name], expected, request)

    def test_the_fallback_counts_each_kept_demand(self):
        # Both attempts are too short. The second one meets one demand more.
        for request, better in (("A fox named Pip.", "Pip ran."), ("In two paragraphs.", "He ran.\n\nHe hid.")):
            self.assertEqual(choose(["He ran.", better], [True, True], request), (1, False), request)


class RequestTests(unittest.TestCase):
    def test_lengths_are_true_at_the_edges_they_mention(self):
        for count in (100, 120, 150, 180, 200):
            story = " ".join((make_story() + " la" * 99).split()[:count])
            for seed in range(400):
                self.assertEqual(false_claims(build_example(story, random.Random(seed))), [], count)

    def test_a_new_name_never_belongs_to_another_character(self):
        others = {name for name in sorted(MALE)[::2] if not name.startswith("Z")}
        story = make_story("Zane") + "\n\n" + " ".join(f"{name} waved." for name in sorted(others))
        names = {re.search(r"named (\w+)", build_example(story, random.Random(seed)).story)[1] for seed in range(60)}
        self.assertGreater(len(names), 10)
        self.assertFalse(names & others)

    def test_every_quotation_in_a_summary_must_be_in_the_story(self):
        for said, used in (("Turn it slowly", True), ("go away", False)):
            summary = f'Tim says "I will try" and the owl says "{said}" about the silver key.'
            claims = [build_example(STORIES[0][0], random.Random(seed), summary).claims for seed in range(60)]
            self.assertEqual(any("summary" in claim for claim in claims), used, said)

    def test_a_lone_quotation_mark_spoils_a_summary(self):
        for seed in range(60):
            example = build_example(STORIES[0][0], random.Random(seed), 'Tim opens a wooden box with a "silver key.')
            self.assertNotIn("summary", example.claims)

    def test_a_description_goes_to_the_right_character(self):
        self.assertEqual(_find_character(make_story()), {"name": "Tim", "kind": "boy", "trait": "little", "plain": True})
        self.assertIsNone(_find_character("Once there was a girl with a dog. Her name was Lily. Lily ran. Lily hid."))

    def test_summaries_fit_their_sentence_and_stated_limits_equal_the_claims(self):
        mistakes = (r"(?:where|which|story how|tale how) about\b", r"(?:story|tale|kids|children) [A-Z]", r"[^.?] Thank",
                    r"(?<![Tt]ell me)(?<! about) how ", r"(?:where|which|how) a curious",  # that summary has two sentences
                    r"\b(?:[Ww]rite|[Cc]reate|[Ss]hare|[Gg]ive|[Tt]ell)(?: me)? (?:story|tale)\b",
                    r"(?:where|which| how|, an?) [^.?\n]* in (?:[a-z]+ )*\d[^.?]* words")  # "Ember, a dragon in 100 words"
        summaries = [(0, "The owl helps Tim open a wooden box."), *((n, STORIES[n][1]) for n in (0, 1, 2))]
        for seed in range(8000):
            number, summary = summaries[seed % 4]
            example = build_example(STORIES[number][0], random.Random(seed), summary)
            request = example.request or ""
            self.assertEqual(false_claims(example) + (bad_grammar(request) if request else []), [], request)
            self.assertNotRegex(request, "|".join(mistakes))
            for word, limit in re.findall(r"(about|around|roughly|under|less than|fewer than) (\d+) words", request, re.I):
                low, high = (-(-9 * int(limit) // 10), 11 * int(limit) // 10) if word.lower() in ("about", "around", "roughly") \
                    else (0, int(limit) - 1)
                self.assertEqual((example.claims["word_min"], example.claims["word_max"]), (low, high), request)


class DataTests(unittest.TestCase):
    def test_the_embargo_reads_the_request_too(self):
        items = [(number, STORIES[0][0], "Tim opens a wooden box with a silver key on his birthday.") for number in range(60)]
        embargo = types.SimpleNamespace(hits=lambda request, story: "birthday" in f"{request} {story}")
        with mock.patch.dict(data._state, embargo=embargo):
            examples = data._examples(("seed", False, items))
        self.assertIn(None, examples)
        self.assertFalse([example for example in examples if example and "birthday" in (example.request or "")])

    def test_summaries_belong_to_their_story_and_only_completed_ones_count(self):
        rows = [{"story_id": story, "prompt_id": prompt, "target_tokens": size, "summary": f"{story} {prompt} {size}",
                 "status": "error" if story == 7 else "completed"}
                for story in range(40) for prompt in range(10) for size in (8, 16, 32, 64)]
        random.Random(0).shuffle(rows)
        wanted = [0, 7, 2, *range(10, 30)]
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            pq.write_table(pa.Table.from_pylist(rows), f"{folder}/part.parquet")
            first, second = (column.to_pylist() for column in data.choose_summaries([f"{folder}/part.parquet"], wanted, 2, 1))
        self.assertNotEqual(first, second)
        for column in (first, second):
            self.assertEqual([text and int(text.split()[0]) for text in column], [0, None, 2, *range(10, 30)])
            prompts, sizes = (Counter(text.split()[part] for text in column if text) for part in (1, 2))
            self.assertNotIn("6", prompts)
            self.assertNotIn("64", sizes)

    def test_an_existing_folder_is_refused_before_any_work(self):
        with TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()) as errors:
            names = ("--luna", "--tiny", "--simple", "--out")
            arguments = ["data", *(part for name in names for part in (name, folder)), "--embargo", __file__, "0"]
            with mock.patch.object(sys, "argv", arguments), self.assertRaises(SystemExit):
                data.main()
        self.assertIn("already exists", errors.getvalue())


class Corpus(test_v2_data.BuildTests):
    """The small corpus of the data tests, with validation stories that share a group or nearly copy each other."""

    @classmethod
    def build(cls, out, workers):
        if workers != 1:
            return types.SimpleNamespace(stdout="")
        groups = [f"t{index // 2}-{index % 2}" for index in range(40)]
        pq.write_table(pa.table({"story": cls.simple_test, "generation_id": groups}),
                       cls.folder / "simple/data/test-00000-of-00001.parquet")
        copies = [story.replace("went home happy", "went home very happy") for story in cls.valid[10:20]]
        stories = cls.valid + copies
        pq.write_table(pa.table({"split": ["validation"] * 50, "story_id": range(50), "story": stories}),
                       cls.folder / "luna/stories/validation.parquet")
        (cls.folder / "tiny/TinyStoriesV2-GPT4-valid.txt").write_text("\n<|endoftext|>\n".join(stories))
        return super().build(out, workers, "--validation-stories", "18")


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(Corpus.doClassCleanups)
        Corpus.setUpClass()
        corpus, tokenizer = Corpus("test_folder_and_manifest"), data.StoryTokenizer.load(Corpus.out / "tokenizer.json")
        cls.passes = [corpus.documents(f"train-{number}.bin", tokenizer) for number in range(2)]
        cls.validation = {source: [json.loads(line) for line in (Corpus.out / f"val-{source}.jsonl").read_text().splitlines()]
                          for source in ("tiny", "simple")}

    @staticmethod
    def key(story):
        """The story without its names."""
        return " ".join(word for word in re.findall(r"[\w']+", story) if word.islower())

    def test_each_pass_has_its_own_order_and_summaries(self):
        # A row starts with the oldest waiting document, so document 0 is the first of its pass.
        self.assertNotEqual(*(self.key(documents[0][1]) for documents in self.passes))
        # The corpus has two summaries per story. Only one of them says "looks for a".
        kinds = [{self.key(story): "looks for a" in request for request, story in documents
                  if request and re.search("looks for a|goes home happy", request)} for documents in self.passes]
        both = kinds[0].keys() & kinds[1].keys()
        self.assertGreater(len(both), 20)
        self.assertGreater(sum(kinds[0][story] != kinds[1][story] for story in both), len(both) // 5)

    def test_reserved_openers_are_for_validation_only(self):
        training = [request for documents in self.passes for request, _ in documents if request]
        held_out = [row["request"] for rows in self.validation.values() for row in rows if row["request"]]
        for requests, expected in ((training, {False}), (held_out, {True})):
            self.assertEqual({any(opener.strip().lower() in request.lower() for opener, _ in HELD_OUT_OPENERS)
                              for request in requests}, expected)

    def test_validation_stories_have_different_groups_and_are_no_near_copies(self):
        counts = Corpus.manifest["counts"]
        for source, reason in (("tiny", "near_duplicate_of_validation"), ("simple", "validation_group")):
            self.assertGreater(counts[f"{source}_validation"][reason], 0)
            self.assertGreater(counts[f"{source}_validation"]["not_needed"], 0)
        for source in counts.values():
            self.assertEqual(source["read"], sum(source.values()) - source["read"])
        groups = {self.key(data.clean_story(story)[0] or ""): index // 2 for index, story in enumerate(Corpus.simple_test)}
        chosen = [groups[self.key(row["story"])] for row in self.validation["simple"]]
        self.assertEqual(len(set(chosen)), 18)
        self.assertEqual(len({self.key(row["story"]).replace(" very ", " ") for row in self.validation["tiny"]}), 18)

    def test_the_manifest_reports_what_the_files_hold(self):
        self.assertEqual(Corpus.manifest["embargo_sha256"], Corpus.embargo[1])
        for source, rows in self.validation.items():
            report, claims = Corpus.manifest["requests"][f"val-{source}.bin"], [row["claims"] for row in rows]
            kinds = Counter(claim["kind"] for claim in claims)
            self.assertEqual({kind: share for kind, share in report["kind_shares"].items() if share},
                             {kind: round(count / 18, 4) for kind, count in kinds.items()})
            for share, name in (("length", "word_min"), ("paragraph", "paragraph_count")):
                self.assertEqual(report[f"{share}_share_of_requests"],
                                 round(sum(name in claim for claim in claims) / (18 - kinds["none"]), 4))
            tokens = data.np.fromfile(Corpus.out / f"val-{source}.bin", dtype="<u2")
            self.assertAlmostEqual(report["padding_share"], (tokens == 0).mean(), places=4)


class CloudTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "input/data").mkdir(parents=True)
        (self.root / "input/data/manifest.json").write_text("{}")

    def run_job(self, script, job, trainer):
        """Run a job script with a stand-in trainer and return its receipt."""
        job["manifest_sha256"] = common.digest(self.root / "input/data/manifest.json")
        output = Path(TemporaryDirectory(dir=self.root, delete=False).name)
        with (mock.patch.multiple(common, INPUT=self.root / "input", OUTPUT=output, require_gpus=lambda: None,
                                  trainer=trainer, kill=lambda *_: None, GpuMonitor=contextlib.nullcontext),
              contextlib.redirect_stdout(io.StringIO())):
            runpy.run_path(str(ROOT / "cloud" / script), init_globals={"job": job, "code": self.root})
        return json.loads((output / "receipt.json").read_text())

    def test_training_job_waits_the_wall_time_and_reports_one_failed_arm(self):
        waits = []

        def trainer(code, data, out, gpus, options):
            return types.SimpleNamespace(wait=lambda timeout: waits.append(timeout) or int(out.name == "bad"))

        arms = [{"name": name, "gpus": [0], "options": {"wall-seconds": 30_000}} for name in ("good", "bad")]
        receipt = self.run_job("train.py", {"arms": arms}, trainer)
        self.assertEqual((receipt["status"], receipt["exit_codes"]), ("failed", {"good": 0, "bad": 1}))
        self.assertGreater(min(waits), 30_000)

    def test_the_drill_fails_without_lost_steps_or_with_another_loss(self):
        def rehearse(saved, drift):
            def trainer(code, data, out, gpus, options):
                (out / "checkpoints").mkdir(parents=True, exist_ok=True)
                resumed, broken = "resume" in options, out.name == "drill-broken"
                steps = range(1, 4 if broken and not resumed else 7)
                (out / "metrics.jsonl").write_text("".join(
                    json.dumps({"step": step, "loss": 2 + drift * (resumed and step == 6)}) + "\n" for step in steps))
                (out / f"checkpoints/checkpoint-{saved:08d}.pt.sha256").touch()
                return types.SimpleNamespace(wait=lambda **_: 0, poll=lambda: None)
            job = {"options": {}, "benchmarks": [], "drill_steps": 6, "kill_after_step": 3}
            with mock.patch("subprocess.run", return_value=types.SimpleNamespace(stdout="", returncode=0)):
                return self.run_job("rehearse.py", job, trainer)["status"]

        self.assertEqual([rehearse(2, 0), rehearse(3, 0), rehearse(2, 0.1)], ["complete", "failed", "failed"])

    def test_the_launch_command_keeps_an_option_of_zero(self):
        with mock.patch.object(common.subprocess, "Popen") as popen, contextlib.redirect_stdout(io.StringIO()):
            common.trainer(ROOT, "data", Path("out"), [0, 1], {"warmup-steps": 0, "compile": True, "resume": False})
        self.assertEqual(popen.call_args.args[0][-3:], ["--warmup-steps", "0", "--compile"])

    def test_two_copies_of_the_data_are_an_error(self):
        (self.root / "input/old").mkdir()
        (self.root / "input/old/manifest.json").write_text("{}")
        digest = common.digest(self.root / "input/old/manifest.json")
        with mock.patch.object(common, "INPUT", self.root / "input"), self.assertRaisesRegex(ValueError, "found 2"):
            common.data_folder(digest)

    def test_notebooks_are_private(self):
        (self.root / "job.json").write_text(json.dumps({"entry": "data.py", "slug": "s", "title": "t", "gpu": False, "job": {}}))
        render.render(self.root)
        self.assertIs(json.loads((self.root / "kernel-metadata.json").read_text())["is_private"], True)


def load_tests(loader, tests, pattern):
    """Leave out the tests that Corpus inherits. test_v2_data.py runs them."""
    cases = [case for case in globals().values() if isinstance(case, type) and issubclass(case, unittest.TestCase)]
    return unittest.TestSuite(loader.loadTestsFromTestCase(case) for case in cases if case is not Corpus)


if __name__ == "__main__":
    unittest.main()
