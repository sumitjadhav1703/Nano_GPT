import math
import unittest

from storygpt.maxtext import V3_500M, maxtext_config

from cloud.maxtext_run import SHAPES, best_pick, failure, overrides, read_eval, read_steps, summary


LOG = """I1224 step stuff
completed step: 0, seconds: 40.100, TFLOP/s/device: 2.000, Tokens/s/device: 100.000, total_weights: 65536, loss: 10.400
completed step: 1, seconds: 0.500, TFLOP/s/device: 80.000, Tokens/s/device: 9000.000, total_weights: 65536, loss: 10.300
completed step: 2, seconds: 0.400, TFLOP/s/device: 100.000, Tokens/s/device: 11000.000, total_weights: 65536, loss: 10.200
completed step: 3, seconds: 0.400, TFLOP/s/device: 98.500, Tokens/s/device: 10900.000, total_weights: 65536, loss: 10.100
completed step: 12, seconds: 0.400, TFLOP/s/device: 99.000, Tokens/s/device: 10950.000, total_weights: 65536, loss: 9.900
completed step: 104, seconds: 0.400, TFLOP/s/device: 99.000, Tokens/s/device: 10950.000, total_weights: 65536, loss: nan
"""


class OverridesTest(unittest.TestCase):
    def test_the_500m_shape_is_our_design(self):
        args = dict(item.split("=", 1) for item in overrides(SHAPES["500m"], run="b", out="/o", steps=40, batch=16))
        self.assertEqual((args["base_num_decoder_layers"], args["base_emb_dim"], args["base_num_query_heads"],
                          args["base_num_kv_heads"], args["head_dim"], args["base_mlp_dim"]),
                         ("28", "1280", "10", "2", "128", "3584"))
        self.assertEqual((args["vocab_size"], args["max_target_length"], args["decoder_block"]), ("32768", "2048", "qwen3"))
        self.assertEqual((args["use_qk_norm"], args["logits_via_embedding"], args["dataset_type"]), ("true", "false", "synthetic"))
        self.assertEqual((args["steps"], args["per_device_batch_size"], args["run_name"]), ("40", "16", "b"))

    def test_model_settings_are_the_ones_the_converter_reads(self):
        args = dict(item.split("=", 1) for item in overrides(SHAPES["500m"], run="b", out="/o", steps=1, batch=1))
        for key, value in maxtext_config(V3_500M).items():
            if not isinstance(value, list):
                self.assertEqual(args[key].lower(), str(value).lower(), key)

    def test_checkpoints_are_off_unless_asked(self):
        plain = dict(item.split("=", 1) for item in overrides(SHAPES["125m"], run="a", out="/o", steps=5, batch=8))
        saved = dict(item.split("=", 1) for item in overrides(SHAPES["125m"], run="a", out="/o", steps=5, batch=8,
                                                              checkpoint_every=2))
        self.assertEqual(plain["enable_checkpointing"], "false")
        self.assertEqual((saved["enable_checkpointing"], saved["checkpoint_period"]), ("true", "2"))

    def test_goodput_reporting_to_google_cloud_is_off(self):
        # Off a Google Cloud VM it only logs metadata errors.
        values = dict(item.split("=", 1) for item in overrides(SHAPES["125m"], run="a", out="/o", steps=5, batch=8))
        for name in ("enable_goodput_recording", "monitor_goodput", "enable_gcp_goodput_metrics"):
            self.assertEqual(values[name], "false", name)

    def test_one_host_runs_without_the_google_cloud_distributed_setup(self):
        # With checkpoints on, MaxText asked the Google Cloud metadata server for the TPU layout; Kaggle has none.
        values = dict(item.split("=", 1) for item in overrides(SHAPES["500m"], run="a", out="/o", steps=5, batch=8,
                                                               checkpoint_every=2))
        self.assertEqual(values["skip_jax_distributed_system"], "true")

    def args(self, shape="125m", **options):
        return dict(item.split("=", 1) for item in overrides(SHAPES[shape], run="a", out="/o", steps=100, batch=32,
                                                             **options))

    def test_real_data_is_our_pretokenized_parquet(self):
        data = {"train": "/d/train/*.parquet", "eval": "/d/val/*.parquet", "tokenizer": "/t", "eval_every": 50,
                "eval_steps": 20}
        values = self.args(data=data)
        self.assertEqual({key: values[key] for key in (
            "dataset_type", "grain_file_type", "grain_train_files", "grain_eval_files", "tokenize_train_data",
            "tokenize_eval_data", "packing", "grain_packing_type", "tokenizer_type", "tokenizer_path",
            "add_bos", "add_eos", "eval_interval", "eval_steps", "eval_per_device_batch_size")},
            {"dataset_type": "grain", "grain_file_type": "parquet", "grain_train_files": "/d/train/*.parquet",
             "grain_eval_files": "/d/val/*.parquet", "tokenize_train_data": "false", "tokenize_eval_data": "false",
             "packing": "true", "grain_packing_type": "first_fit", "tokenizer_type": "huggingface",
             "tokenizer_path": "/t", "add_bos": "false", "add_eos": "false", "eval_interval": "50",
             "eval_steps": "20", "eval_per_device_batch_size": "32"})
        self.assertEqual(self.args()["dataset_type"], "synthetic")

    def test_a_rate_gives_the_wsd_schedule(self):
        values = self.args(rate=2e-3)
        self.assertEqual((values["learning_rate"], values["lr_schedule_type"], values["warmup_steps_fraction"],
                          values["wsd_decay_steps_fraction"], values["wsd_decay_style"],
                          values["learning_rate_final_fraction"]), ("0.002", "wsd", "0.03", "0.2", "linear", "0.01"))
        self.assertNotIn("learning_rate", self.args())  # the speed tests keep MaxText's defaults

    def test_muon_has_adamw_sized_updates_and_the_same_weight_decay(self):
        self.assertEqual(self.args()["opt_type"], "adamw")
        values = self.args(optimizer="muon")
        self.assertEqual((values["opt_type"], values["muon_type"], values["muon_consistent_rms"],
                          values["muon_weight_decay"], values["adam_weight_decay"]),
                         ("muon", "optax_muon", "0.2", "0.1", "0.1"))

    def test_the_moe_proxy_is_qwen3_moe_without_dropped_tokens(self):
        values = self.args("moe")
        self.assertEqual((values["decoder_block"], values["num_experts"], values["num_experts_per_tok"],
                          values["base_moe_mlp_dim"], values["base_mlp_dim"], values["capacity_factor"],
                          values["norm_topk_prob"], values["load_balance_loss_weight"]),
                         ("qwen3_moe", "8", "2", "1024", "1024", "-1", "true", "0.01"))
        self.assertNotIn("num_experts", self.args())

    def test_the_ablation_shapes_match_the_125m_compute(self):
        def layer_parameters(shape, active=True):
            d, n, k = shape["width"], shape["heads"], shape["kv_heads"]
            h = d // n
            experts = shape.get("experts_per_token" if active else "experts", 1)
            return 2 * d * n * h + 2 * d * k * h + experts * 3 * d * shape["hidden"]

        base = SHAPES["125m"]["layers"] * layer_parameters(SHAPES["125m"])
        for name in ("wide", "moe"):
            shape = SHAPES[name]
            self.assertAlmostEqual(shape["layers"] * layer_parameters(shape) / base, 1, delta=.03, msg=name)
            self.assertEqual(shape["width"] // shape["heads"] % 64, 0, name)
        self.assertLess(SHAPES["wide"]["layers"], SHAPES["125m"]["layers"])
        self.assertGreater(SHAPES["moe"]["layers"] * layer_parameters(SHAPES["moe"], active=False), 3 * base)


class ReadStepsTest(unittest.TestCase):
    def test_reads_every_completed_step(self):
        steps = read_steps(LOG)
        self.assertEqual([step["step"] for step in steps], [0, 1, 2, 3, 12, 104])
        self.assertEqual(steps[2]["tflops"], 100.0)
        self.assertEqual((steps[3]["loss"], steps[4]["loss"]), (10.1, 9.9))
        self.assertTrue(math.isnan(steps[5]["loss"]))

    def test_summary_skips_the_compile_steps_and_takes_the_median(self):
        result = summary(read_steps(LOG)[:4], skip=2, peak=197.0)
        self.assertEqual(result["steps"], 2)
        self.assertAlmostEqual(result["tflops"], 99.25)
        self.assertAlmostEqual(result["mfu"], 99.25 / 197.0)
        self.assertEqual((result["first_step"], result["last_step"], result["last_loss"]), (0, 3, 10.1))

    def test_reads_the_eval_lines(self):
        text = LOG + ("Completed eval after train step 99, loss=3.125, perplexity=22.760, total_weights=5242880, "
                      "avg_z_loss=0.000\nCompleted eval step: 3, running loss=3.2\n"
                      "Completed eval after train step 199, loss=nan, perplexity=nan, total_weights=5242880.0, "
                      "avg_z_loss=0.000\n")
        evals = read_eval(text)
        self.assertEqual(evals[0], {"step": 99, "loss": 3.125, "weights": 5242880.0})
        self.assertEqual(evals[1]["step"], 199)
        self.assertTrue(math.isnan(evals[1]["loss"]))

    def test_summary_of_a_failed_run_is_empty(self):
        self.assertEqual(summary([], skip=2, peak=197.0), {"steps": 0})


class BestPickTest(unittest.TestCase):
    def test_the_lowest_finished_pick_arm_wins(self):
        arms = {"lr1e-3": {"pick": True, "mean_loss": 3.1}, "lr2e-3": {"pick": True, "mean_loss": 3.0},
                "lr4e-3": {"pick": True, "mean_loss": float("nan")}, "muon": {"mean_loss": 2.5},
                "lr8e-3": {"pick": True}}
        self.assertEqual(best_pick(arms), "lr2e-3")

    def test_no_finished_pick_arm_gives_none(self):
        self.assertIsNone(best_pick({"a": {"pick": True}, "b": {"mean_loss": 1.0}}))


class FailureTest(unittest.TestCase):
    GOOD = {"exit": 0, "first_steps": [[0, 10.9], [1, 10.8], [2, 10.6]], "last_loss": 7.2, "checkpoints": [0, 32, 39],
            "eval": [{"step": 9, "loss": 8.0, "weights": 1.0}], "mean_loss": 7.5}

    def test_a_clean_run_passes(self):
        self.assertIsNone(failure(self.GOOD, dense=True))
        self.assertIsNone(failure(self.GOOD | {"mean_loss": None}, dense=False))

    def test_each_problem_is_named(self):
        for change, dense, words in (({"exit": 1}, True, "exit"), ({"first_steps": []}, True, "no steps"),
                                     ({"first_steps": [[0, 12.5]]}, True, "start"),
                                     ({"last_loss": 10.9}, True, "fall"), ({"last_loss": float("nan")}, True, "fall"),
                                     ({"checkpoints": []}, True, "checkpoint"), ({"eval": []}, False, "eval"),
                                     ({"mean_loss": None}, True, "per-source"),
                                     ({"branch_step": 32}, True, "resume")):
            with self.subTest(change=change):
                self.assertIn(words, failure(self.GOOD | change, dense))
        self.assertIsNone(failure(self.GOOD | {"branch_step": 32, "first_steps": [[33, 7.9]]}, True))


if __name__ == "__main__":
    unittest.main()
