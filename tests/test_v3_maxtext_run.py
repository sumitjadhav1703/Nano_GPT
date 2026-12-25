import math
import unittest

from storygpt.maxtext import V3_500M, maxtext_config

from cloud.maxtext_run import SHAPES, overrides, read_steps, summary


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

    def test_summary_of_a_failed_run_is_empty(self):
        self.assertEqual(summary([], skip=2, peak=197.0), {"steps": 0})


if __name__ == "__main__":
    unittest.main()
