"""MaxText for our own decoder shapes: installing it, its command lines, running it, and reading its log."""

import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time

from cloud.common import install_engine

PEAK = 197.0  # bf16 TFLOP/s of one v5e chip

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


def best_pick(arms):
    """The finished arm marked pick with the lowest mean per-source validation loss, or None."""
    done = {name: arm["mean_loss"] for name, arm in arms.items()
            if arm.get("pick") and math.isfinite(arm.get("mean_loss", math.nan))}
    return min(done, key=done.get) if done else None


def start_engine(install, venv="/tmp/maxtext"):
    """Install MaxText into its own environment. Returns what running it needs, and details for the record."""
    started = time.monotonic()
    attempt = install_engine(venv, install)
    environment = os.environ | {"VIRTUAL_ENV": venv, "PATH": f"{venv}/bin:" + os.environ["PATH"],
                                "PYTHONUNBUFFERED": "1"}
    extra = subprocess.run(["install_tpu_pre_train_extra_deps"], env=environment, capture_output=True, text=True)
    python = f"{venv}/bin/python"

    def shell(command):
        done = subprocess.run(command, shell=True, capture_output=True, text=True, env=environment)
        return (done.stdout + done.stderr).strip()

    details = {
        "install_seconds": round(time.monotonic() - started), "install_attempt": attempt,
        "extra_deps_exit": extra.returncode, "extra_deps_tail": (extra.stdout + extra.stderr)[-2000:],
        "devices": shell(f"{python} -c 'import jax; print(jax.devices()); print(jax.devices()[0].device_kind)'"),
        "maxtext": shell(f"{python} -m pip show maxtext 2>/dev/null | head -2 || {python} -c 'import maxtext'"),
    }
    found = shell(f"{python} -c \"import maxtext, pathlib; "
                  f"print(next(pathlib.Path(maxtext.__file__).parent.rglob('configs/base.yml')))\"")
    base = Path(found.splitlines()[-1]) if found else None
    if not base or not base.is_file():
        raise RuntimeError("MaxText base.yml not found: " + found[-500:])
    modules = ["maxtext.trainers.pre_train.train", "MaxText.train"]
    module = next((name for name in modules if subprocess.run([python, "-c", f"import {name}"], env=environment,
                                                               capture_output=True).returncode == 0), modules[0])
    return {"python": python, "module": module, "base": base, "environment": environment,
            "details": details | {"base_yml": str(base), "train_module": module}}


def stop_group(process):
    """Kill MaxText and every child: a forked child keeps the TPU open, and the next run then cannot start."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    for _ in range(60):
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(2)
    print("STILL_RUNNING", process.pid, flush=True)


def run(engine, path, arguments, timeout, stop_after=None):
    """Run MaxText once with its log in `path`; with stop_after, kill it once that step is logged.
    Returns the log text and the exit code."""
    with Path(path).open("w") as stream:
        process = subprocess.Popen([engine["python"], "-m", engine["module"], str(engine["base"]), *arguments],
                                   env=engine["environment"], stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        end = time.monotonic() + timeout
        while process.poll() is None and time.monotonic() < end:
            time.sleep(5)
            if stop_after is not None and any(step["step"] >= stop_after for step in read_steps(Path(path).read_text())):
                break
        stop_group(process)
    text = Path(path).read_text()
    print("RUN", Path(path).stem, process.returncode, json.dumps(summary(read_steps(text), skip=3, peak=PEAK)),
          flush=True)
    return text, process.returncode


def failure(record, dense):
    """Why a finished arm's record cannot be trusted, or None. A failing smoke arm stops the session early."""
    steps = record.get("first_steps") or []
    if record.get("exit") != 0:
        return f"exit code {record.get('exit')}"
    if not steps:
        return "no steps logged"
    last = record.get("last_loss", math.nan)
    if "branch_step" in record:
        if steps[0][0] != record["branch_step"] + 1:
            return f"did not resume after step {record['branch_step']}: first step {steps[0][0]}"
        if not math.isfinite(last):
            return "loss is not finite"
    elif not 10 <= steps[0][1] <= 11.5:
        return f"start loss {steps[0][1]}, not about ln 32768 = 10.4"
    elif not last < steps[0][1] - 1:
        return f"loss did not fall: {steps[0][1]} to {last}"
    if not record.get("checkpoints"):
        return "no checkpoint saved"
    if not record.get("eval"):
        return "no eval lines in the log"
    if dense and record.get("mean_loss") is None:
        return "no per-source loss: " + str(record.get("eval_error", ""))[-500:]
    return None
