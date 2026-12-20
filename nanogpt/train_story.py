"""Train the lecture GPT on whole stories or request–story pairs on cloud CUDA."""

import argparse
import hashlib
import io
import json
import math
import re
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from model import EXPECTED, build_model
from train import CONFIG, SEED, checkpoint_paths, commit_checkpoint, validate_pair, write_json


STORY_END = "\n<END_STORY>"
PROFILES = {
    "small": dict(CONFIG, block_size=1536),
    "large": dict(CONFIG, block_size=1536, n_embd=256, n_layer=6),
}
LEGACY_PARENT_SHA256 = "85bea4b2829c7db63014c2a3e2b9b551fb0f623580707daaa1bacd9b95e6db42"
POSITION = "position_embedding_table.weight"


def story_prompt(request):
    return f"Request:\n{request}\nStory:\n"


def encode_record(record, mode, context):
    if mode == "sft":
        if not isinstance(record, dict) or record.keys() != {"request", "story"}:
            raise ValueError("Expected a request/story object")
        request = record["request"]
        if not isinstance(request, str) or not request.strip() or "\nStory:" in request or STORY_END in request:
            raise ValueError("Invalid story request")
        prefix = story_prompt(request).encode("utf-8")
        story = record["story"]
    else:
        prefix = b""
        story = record
    if not isinstance(story, str) or not story.strip() or STORY_END in story:
        raise ValueError("Expected a nonempty story without the terminal marker")
    tokens = prefix + (story + STORY_END).encode("utf-8")
    if len(tokens) - 1 > context:
        raise ValueError("Full story does not fit the context")
    return tokens, max(0, len(prefix) - 1)


def load_data(folder, mode, context):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    datasets = []
    for split in ("train", "validation"):
        payload = (folder / f"{split}.jsonl").read_bytes()
        expected = manifest["splits"][split]
        rows = payload.splitlines()
        if not rows or len(rows) != expected["stories"] or hashlib.sha256(payload).hexdigest() != expected["sha256"]:
            raise ValueError(f"Story split count or SHA-256 mismatch: {split}")
        samples = []
        for line, row in enumerate(rows, 1):
            try:
                samples.append(encode_record(json.loads(row), mode, context))
            except ValueError as error:
                raise ValueError(f"{split}.jsonl:{line}: {error}") from error
        datasets.append(samples)
    return manifest, *datasets


def make_batch(samples, device):
    length = max(len(tokens) - 1 for tokens, _ in samples)
    inputs, targets = [], []
    count = 0
    for tokens, masked in samples:
        pad = length - len(tokens) + 1
        inputs.append(list(tokens[:-1]) + [0] * pad)
        targets.append([-100] * masked + list(tokens[masked + 1:]) + [-100] * pad)
        count += len(tokens) - 1 - masked
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device), count


def loss_sum(model, batch):
    x, y, _ = batch
    logits, _ = model(x)
    return F.cross_entropy(logits.transpose(1, 2), y, reduction="sum")


@torch.inference_mode()
def evaluate(model, samples, microbatch, device):
    model.eval()
    loss, count = torch.zeros((), device=device), 0
    for offset in range(0, len(samples), microbatch):
        batch = make_batch(samples[offset:offset + microbatch], device)
        loss += loss_sum(model, batch)
        count += batch[2]
    model.train()
    average = loss.item() / count
    if not math.isfinite(average):
        raise RuntimeError("Non-finite story validation loss")
    return average, count


def learned_weights(model):
    return {name: parameter.detach().cpu() for name, parameter in model.named_parameters()}


def load_learned(model, weights):
    parameters = dict(model.named_parameters())
    if parameters.keys() != weights.keys() or any(
        weights[name].shape != value.shape or weights[name].dtype != value.dtype
        for name, value in parameters.items()
    ):
        raise ValueError("Checkpoint learned parameters do not match the model")
    # Attention masks are deterministic buffers constructed by the pinned classes.
    model.load_state_dict(dict(model.named_buffers()) | weights, strict=True)


@torch.inference_mode()
def migrate_legacy(model, checkpoint, device):
    signature, weights = checkpoint["signature"], checkpoint["weights"]
    if (signature.get("mode") != "gpt" or signature.get("config") != CONFIG
            or signature.get("source_sha256") != EXPECTED["gpt.py"][0] or checkpoint.get("step") != 320_000):
        raise ValueError("Expected the verified 320,000-update legacy mixture checkpoint")
    previous = build_model(CONFIG, device).eval()
    if previous.state_dict().keys() != weights.keys() or any(
        weights[name].shape != value.shape or weights[name].dtype != value.dtype
        for name, value in previous.state_dict().items()
    ):
        raise ValueError("Legacy checkpoint tensors do not match its recipe")
    for name, buffer in previous.named_buffers():
        if not torch.equal(weights[name], buffer.cpu()):
            raise ValueError(f"Legacy checkpoint has a changed deterministic buffer: {name}")
    previous.load_state_dict(weights, strict=True)
    learned = {name: weights[name] for name, _ in previous.named_parameters()}
    positions = dict(model.named_parameters())[POSITION].detach().clone()
    positions[:CONFIG["block_size"]].copy_(learned[POSITION])
    learned[POSITION] = positions
    load_learned(model, learned)
    model.eval()
    for length in (1, 48, CONFIG["block_size"]):
        x = torch.arange(length, device=device).unsqueeze(0)
        torch.testing.assert_close(model(x)[0], previous(x)[0], atol=2e-4, rtol=2e-4)
    model.train()


def initialize(model, args, config, device):
    payload = args.init.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != args.init_sha256:
        raise ValueError("Story initialization checkpoint SHA-256 mismatch")
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if args.mode == "pretrain":
        if digest != LEGACY_PARENT_SHA256 or args.profile != "small":
            raise ValueError("Only the pinned legacy checkpoint can warm-start the small pretrainer")
        migrate_legacy(model, checkpoint, device)
        print(json.dumps({"event": "legacy_logits_verified", "checkpoint_sha256": digest}), flush=True)
    else:
        if (checkpoint.get("format") != "story-v1" or checkpoint.get("mode") != "pretrain"
                or checkpoint.get("config") != config or checkpoint.get("source_sha256") != EXPECTED["gpt.py"][0]):
            raise ValueError("Supervised initialization needs a same-profile story pretraining checkpoint")
        load_learned(model, checkpoint["weights"])
    return {"init_sha256": digest, "init_step": checkpoint["step"]}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--profile", choices=PROFILES, default="small")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--init", type=Path)
    start.add_argument("--resume", action="store_true")
    parser.add_argument("--init-sha256")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--target-bytes", type=int)
    parser.add_argument("--wall-seconds", type=float)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--checkpoint-seconds", type=float, default=1800)
    parser.add_argument("--milestone", type=int, action="append", default=[])
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=2)
    args = parser.parse_args()
    limits = (args.steps, args.target_bytes, args.wall_seconds)
    knobs = (*limits, args.eval_every, args.checkpoint_seconds, args.microbatch, args.accumulate, *args.milestone)
    if not any(value is not None for value in limits) or any(
        value is not None and (not math.isfinite(value) or value <= 0) for value in knobs
    ):
        parser.error("Supply at least one positive limit. All limits and batch settings must be positive")
    if bool(args.init) != bool(args.init_sha256) or (
        args.init_sha256 and not re.fullmatch(r"[a-f0-9]{64}", args.init_sha256)
    ):
        parser.error("--init and a lowercase --init-sha256 must be supplied together")
    if args.mode == "sft" and not (args.init or args.resume):
        parser.error("Supervised training needs --init or --resume")
    if not torch.cuda.is_available():
        parser.error("Cloud CUDA is required for all optimizer steps")
    return args


def stopping_reason(args, step, count, started):
    if args.steps is not None and step >= args.steps:
        return "step_limit"
    if args.target_bytes is not None and count >= args.target_bytes:
        return "target_bytes"
    if args.wall_seconds is not None and time.monotonic() - started >= args.wall_seconds:
        return "wall_time"
    return None


def train_story(args, device):
    started = time.monotonic()
    config = PROFILES[args.profile]
    manifest, training, validation = load_data(args.data, args.mode, config["block_size"])
    validation.sort(key=lambda sample: len(sample[0]))
    signature = {"format": "story-v1", "mode": args.mode, "profile": args.profile,
                 "config": config, "data": manifest, "seed": SEED, "microbatch": args.microbatch,
                 "accumulate": args.accumulate, "source_sha256": EXPECTED["gpt.py"][0],
                 "story_end": STORY_END}
    best_path, last_path = checkpoint_paths(args.out)
    if not args.resume and (best_path.exists() or last_path.exists()):
        raise ValueError("Use --resume or a fresh output directory")

    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = build_model(config, device)
    step, count, best_loss, history = 0, 0, math.inf, []
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        signature.update({key: state["signature"][key] for key in ("init_sha256", "init_step")
                          if key in state["signature"]})
        validate_pair(best, state, signature)
        step, count, best_loss, history = state["step"], state["target_bytes"], state["best"], state["history"]
        load_learned(model, state["weights"])
    elif args.init:
        signature.update(initialize(model, args, config, device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4 if args.mode == "sft" else 3e-4)
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        rng.set_state(state["batch_rng"])
        del state, best

    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    timings = {"training_seconds": 0.0, "validation_seconds": 0.0, "checkpoint_seconds": 0.0}
    start_step, start_count = step, count
    last_checkpoint = time.monotonic()
    pending = {value for value in args.milestone if value > count}
    reason = stopping_reason(args, step, count, started)
    while reason is None:
        update_started = time.monotonic()
        indices = torch.randint(len(training), (args.microbatch * args.accumulate,), generator=rng).tolist()
        samples = [training[index] for index in indices]
        targets = sum(len(tokens) - 1 - masked for tokens, masked in samples)
        optimizer.zero_grad(set_to_none=True)
        update_loss = torch.zeros((), device=device)
        for offset in range(0, len(samples), args.microbatch):
            batch = make_batch(samples[offset:offset + args.microbatch], device)
            loss = loss_sum(model, batch) / targets
            loss.backward()
            update_loss += loss.detach()
        loss = update_loss.item()
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite story training loss")
        optimizer.step()
        torch.cuda.synchronize(device)
        timings["training_seconds"] += time.monotonic() - update_started
        step, count = step + 1, count + targets
        reason = stopping_reason(args, step, count, started)
        crossed = {value for value in pending if value <= count}
        if not (reason or crossed or step % args.eval_every == 0
                or time.monotonic() - last_checkpoint >= args.checkpoint_seconds):
            continue

        validation_started = time.monotonic()
        validation_loss, validation_bytes = evaluate(model, validation, args.microbatch, device)
        timings["validation_seconds"] += time.monotonic() - validation_started
        measurement = {"step": step, "target_bytes": count, "train_batch_loss": loss,
                       "validation_loss": validation_loss, "validation_target_bytes": validation_bytes,
                       "validation_bits_per_byte": validation_loss / math.log(2)}
        history.append(measurement)
        checkpoint_started = time.monotonic()
        weights = learned_weights(model)
        improved = None
        if validation_loss < best_loss:
            best_loss = validation_loss
            improved = dict(signature, weights=weights, step=step, target_bytes=count)
        saved = {"signature": signature, "weights": weights, "optimizer": optimizer.state_dict(),
                 "step": step, "target_bytes": count, "best": best_loss, "history": history,
                 "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device),
                 "batch_rng": rng.get_state()}
        best_path = commit_checkpoint(args.out, saved, improved, best_path)
        if crossed:
            folder = args.out / "milestones"
            folder.mkdir(exist_ok=True)
            pointer = json.loads((args.out / "checkpoint.json").read_bytes())
            for value in sorted(crossed):
                write_json(folder / f"{value}.json", pointer | measurement)
            pending -= crossed
        last_checkpoint = time.monotonic()
        timings["checkpoint_seconds"] += last_checkpoint - checkpoint_started
        print(json.dumps(measurement), flush=True)
        reason = reason or stopping_reason(args, step, count, started)

    if not history:
        raise RuntimeError("The story run reached its limit before the first update")
    best_step = min(history, key=lambda item: item["validation_loss"])["step"]
    elapsed = timings["training_seconds"]
    metrics = {"mode": args.mode, "profile": args.profile, "parameters": sum(p.numel() for p in model.parameters()),
               "gpu": torch.cuda.get_device_name(device), "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
               "completed_steps": step, "training_steps": step - start_step, "target_bytes": count,
               "session_target_bytes": count - start_count, "target_bytes_per_second": ((count - start_count) / elapsed
                                                                                        if elapsed else None),
               "best_step": best_step, "best_validation_loss": best_loss, "stop_reason": reason,
               "session_seconds": time.monotonic() - started, "history": history, **timings}
    metrics.update({key: signature[key] for key in ("init_sha256", "init_step") if key in signature})
    write_json(args.out / "metrics.json", metrics)
    print(json.dumps({key: value for key, value in metrics.items() if key != "history"}), flush=True)


if __name__ == "__main__":
    train_story(parse_args(), torch.device("cuda", 0))
