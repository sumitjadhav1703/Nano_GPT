"""MaxText command lines for our own decoder shapes, and the reading of MaxText's step log."""

import re
import statistics

# Our version 3 shapes. Standalone, because the TPU machine may lack torch; a test checks them against
# storygpt.maxtext.maxtext_config, which the checkpoint converter reads.
SHAPES = {
    "125m": {"layers": 16, "width": 768, "heads": 6, "kv_heads": 2, "hidden": 2048},
    "500m": {"layers": 28, "width": 1280, "heads": 10, "kv_heads": 2, "hidden": 3584},
    "1b": {"layers": 32, "width": 1536, "heads": 12, "kv_heads": 4, "hidden": 5120},
    # Ablations with the compute of 125m: half the depth at 1.5 times the width, and 8 experts of which 2 run.
    "wide": {"layers": 8, "width": 1152, "heads": 9, "kv_heads": 3, "hidden": 2560},
    "moe": {"layers": 16, "width": 768, "heads": 6, "kv_heads": 2, "hidden": 1024, "experts": 8,
            "experts_per_token": 2},
}
STEP = re.compile(r"completed step: (\d+), seconds: ([\d.]+), TFLOP/s/device: ([\d.]+), "
                  r"Tokens/s/device: ([\d.]+).*?loss: ([\d.]+|nan)")
EVAL = re.compile(r"Completed eval after train step (\d+), loss=([\d.]+|nan), .*?total_weights=([\d.]+)")


def overrides(shape, run, out, steps, batch, checkpoint_every=0, extra=(), data=None, rate=None, optimizer="adamw"):
    """key=value arguments for `python -m maxtext.trainers.pre_train.train BASE_YML ...`.

    data: {"train", "eval": parquet globs from storygpt.maxtext_data, "tokenizer": its folder, "eval_every",
    "eval_steps"}; without it the data is synthetic. rate: the peak of a WSD schedule; without it MaxText's default.
    optimizer: "adamw" or "muon"."""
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
    if "experts" in shape:
        values |= {"decoder_block": "qwen3_moe", "num_experts": shape["experts"],
                   "num_experts_per_tok": shape["experts_per_token"], "base_moe_mlp_dim": shape["hidden"],
                   "capacity_factor": -1, "norm_topk_prob": "true", "load_balance_loss_weight": 0.01}
    if data:
        values |= {"dataset_type": "grain", "grain_file_type": "parquet", "grain_train_files": data["train"],
                   "grain_eval_files": data["eval"], "tokenize_train_data": "false", "tokenize_eval_data": "false",
                   "packing": "true", "grain_packing_type": "first_fit", "tokenizer_type": "huggingface",
                   "tokenizer_path": data["tokenizer"], "add_bos": "false", "add_eos": "false",
                   "eval_interval": data["eval_every"], "eval_steps": data["eval_steps"],
                   "eval_per_device_batch_size": batch}
    if rate:
        values |= {"learning_rate": rate, "lr_schedule_type": "wsd", "warmup_steps_fraction": 0.03,
                   "wsd_decay_steps_fraction": 0.2, "wsd_decay_style": "linear", "learning_rate_final_fraction": 0.01}
    values["opt_type"] = optimizer
    if optimizer == "muon":
        # Updates at AdamW's RMS, so AdamW's rate carries over; weights Muon skips (embeddings, head, norms) use AdamW.
        values |= {"muon_type": "optax_muon", "muon_consistent_rms": 0.2, "muon_weight_decay": 0.1,
                   "adam_weight_decay": 0.1}
    return [f"{key}={value}" for key, value in values.items()] + list(extra)


def read_steps(text):
    return [{"step": int(step), "seconds": float(seconds), "tflops": float(tflops), "tokens": float(tokens),
             "loss": float(loss)} for step, seconds, tflops, tokens, loss in STEP.findall(text)]


def read_eval(text):
    return [{"step": int(step), "loss": float(loss), "weights": float(weights)}
            for step, loss, weights in EVAL.findall(text)]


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
