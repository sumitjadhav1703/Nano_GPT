"""MaxText command lines for our own decoder shapes, and the reading of MaxText's step log."""

import re
import statistics

# Our version 3 shapes. Standalone, because the TPU machine may lack torch; a test checks them against
# storygpt.maxtext.maxtext_config, which the checkpoint converter reads.
SHAPES = {
    "125m": {"layers": 16, "width": 768, "heads": 6, "kv_heads": 2, "hidden": 2048},
    "500m": {"layers": 28, "width": 1280, "heads": 10, "kv_heads": 2, "hidden": 3584},
    "1b": {"layers": 32, "width": 1536, "heads": 12, "kv_heads": 4, "hidden": 5120},
}
STEP = re.compile(r"completed step: (\d+), seconds: ([\d.]+), TFLOP/s/device: ([\d.]+), "
                  r"Tokens/s/device: ([\d.]+).*?loss: ([\d.]+|nan)")


def overrides(shape, run, out, steps, batch, checkpoint_every=0, extra=()):
    """key=value arguments for `python -m maxtext.trainers.pre_train.train BASE_YML ...`."""
    values = {
        "decoder_block": "qwen3", "base_emb_dim": shape["width"], "base_num_query_heads": shape["heads"],
        "base_num_kv_heads": shape["kv_heads"], "head_dim": shape["width"] // shape["heads"],
        "base_mlp_dim": shape["hidden"], "base_num_decoder_layers": shape["layers"], "vocab_size": 32768,
        "max_target_length": 2048, "rope_min_timescale": 1, "rope_max_timescale": 100000,
        "normalization_layer_epsilon": 1e-06, "use_qk_norm": "true", "logits_via_embedding": "false",
        "normalize_embedding_logits": "false", "scan_layers": "true", "param_scan_axis": 1,
        "run_name": run, "base_output_directory": out, "dataset_type": "synthetic", "steps": steps,
        "per_device_batch_size": batch, "enable_checkpointing": "true" if checkpoint_every else "false",
        "log_period": 1, "enable_goodput_recording": "false", "monitor_goodput": "false",
        "enable_gcp_goodput_metrics": "false", "skip_jax_distributed_system": "true",
    }
    if checkpoint_every:
        values["checkpoint_period"] = checkpoint_every
    return [f"{key}={value}" for key, value in values.items()] + list(extra)


def read_steps(text):
    return [{"step": int(step), "seconds": float(seconds), "tflops": float(tflops), "tokens": float(tokens),
             "loss": float(loss)} for step, seconds, tflops, tokens, loss in STEP.findall(text)]


def summary(steps, skip, peak):
    """Median speed after the first `skip` steps, which include compilation."""
    timed = steps[skip:]
    if not timed:
        return {"steps": 0}
    tflops = statistics.median(step["tflops"] for step in timed)
    return {"steps": len(timed), "first_step": steps[0]["step"], "last_step": steps[-1]["step"],
            "tflops": tflops, "mfu": tflops / peak,
            "tokens_per_device": statistics.median(step["tokens"] for step in timed),
            "last_loss": steps[-1]["loss"]}
