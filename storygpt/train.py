"""Train the version 2 story model on cloud CUDA, on one GPU or on several through torchrun."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .generate import FORMAT, load_model
from .model import Config, StoryGPT, segments, summed_loss  # segments: re-exported for tests
from .tokenizer import PAD

ROW = 513
SOURCES = ("tiny", "simple")
BETAS, EPS, WEIGHT_DECAY, CLIP = (0.9, 0.95), 1e-8, 0.1, 1.0
MAX_SKIPPED = 25


# Processes

def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def combine(values, device, operation=dist.ReduceOp.SUM):
    """Combine a list of numbers over all ranks, so that every rank decides from the same values."""
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if world_size() > 1:
        dist.all_reduce(tensor, operation)
    return tensor.tolist()


def on_rank0(function):
    """Run on rank 0 and give every rank the result or the error, so that no rank waits forever."""
    box, failure = [None, None], None
    if rank() == 0:
        try:
            box[0] = function()
        except Exception as error:
            failure = error
            box[1] = f"{type(error).__name__}: {error}"
    if world_size() > 1:
        dist.broadcast_object_list(box)
    if failure:
        raise failure
    if box[1]:
        raise RuntimeError(box[1])
    return box[0]


def report(**event):
    if rank() == 0:
        print(json.dumps(event), flush=True)


# Data

def train_names(manifest):
    numbers = sorted(int(match[1]) for name in manifest["files"] if (match := re.fullmatch(r"train-(\d+)\.bin", name)))
    if not numbers or numbers != list(range(len(numbers))):
        raise ValueError(f"The manifest must list train files 0 to n without gaps, found {numbers}")
    return [f"train-{number}.bin" for number in numbers]


def map_rows(path, row=ROW):
    return np.memmap(path, dtype="<u2", mode="r").reshape(-1, row)


CORPUS_V3 = "storygpt-corpus-v3"


def data_shape(manifest):
    """(row length, vocabulary size, whether attention stops at document ends) of a data folder."""
    if manifest.get("schema") == CORPUS_V3:
        return manifest["row"], manifest["tokenizer"]["vocab_size"], True
    return ROW, Config.vocab_size, False


def tokenizer_sha256(manifest):
    if manifest.get("schema") == CORPUS_V3:
        return manifest["tokenizer"]["sha256"]
    return manifest["files"]["tokenizer.json"]["sha256"]


def _check_file(folder, name, sha256):
    path = folder / name
    if not path.is_file():
        raise ValueError(f"Data file is missing: {name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"Data file does not match its SHA-256: {name}")
    return path


def verify_corpus(folder, manifest, vocab_size):
    """Check a version 3 corpus folder: tokenizer, training shards and validation files."""
    row = manifest["row"]
    _check_file(folder, "tokenizer.json", manifest["tokenizer"]["sha256"])
    if not manifest["shards"] or not manifest["validation"]:
        raise ValueError("The manifest lists no training shards or no validation files")
    for name, record in {**manifest["shards"], **manifest["validation"]}.items():
        path = _check_file(folder, name, record["sha256"])
        if path.stat().st_size != record["rows"] * row * 2:
            raise ValueError(f"Data file does not hold {record['rows']} rows: {name}")
        rows = map_rows(path, row)
        for start in range(0, len(rows), 65536):
            if rows[start:start + 65536].max() >= vocab_size:
                raise ValueError(f"Data file has tokens outside the vocabulary: {name}")


def verify_data(folder, vocab_size=None):
    """Check every file against the manifest. Return the manifest and its SHA-256."""
    payload = (folder / "manifest.json").read_bytes()
    manifest = json.loads(payload)
    vocab_size = vocab_size or data_shape(manifest)[1]
    if manifest.get("schema") == CORPUS_V3:
        verify_corpus(folder, manifest, vocab_size)
        return manifest, hashlib.sha256(payload).hexdigest()
    if manifest.get("schema") != "storygpt-data-v1":
        raise ValueError(f"Unsupported data schema: {manifest.get('schema')}")
    train_names(manifest)
    for name in ("tokenizer.json", *(f"val-{source}.bin" for source in SOURCES)):
        if name not in manifest["files"]:
            raise ValueError(f"The manifest does not list {name}")
    for name, expected in manifest["files"].items():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Data file is missing: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                raise ValueError(f"Data file does not match its SHA-256: {name}")
        if path.suffix != ".bin":
            continue
        if path.stat().st_size != expected["rows"] * ROW * 2:
            raise ValueError(f"Data file does not hold {expected['rows']} rows: {name}")
        rows, targets = map_rows(path), 0
        for start in range(0, len(rows), 65536):
            part = rows[start:start + 65536]
            targets += int(np.count_nonzero(part[:, 1:]))
            if part.max() >= vocab_size:
                raise ValueError(f"Data file has tokens outside the vocabulary: {name}")
        if targets != expected["target_tokens"]:
            raise ValueError(f"Data file has {targets} target tokens, not {expected['target_tokens']}: {name}")
    return manifest, hashlib.sha256(payload).hexdigest()


def open_data(folder, manifest):
    """Return the training passes in order, and the rows and text size of each validation source."""
    if manifest.get("schema") == CORPUS_V3:
        row = manifest["row"]
        return ([map_rows(folder / name, row) for name in sorted(manifest["shards"])],
                {name.removeprefix("val-").removesuffix(".bin"): (map_rows(folder / name, row), None)
                 for name in sorted(manifest["validation"])})
    passes = [map_rows(folder / name) for name in train_names(manifest)]
    validation = {source: (map_rows(folder / f"val-{source}.bin"), manifest["files"][f"val-{source}.bin"]["text_bytes"])
                  for source in SOURCES}
    return passes, validation


def select_rows(step, batch, rank, world, sizes):
    """Return this rank's (file, row) pairs. Step s owns global rows s*batch to (s+1)*batch, wrapping at the end."""
    total = sum(sizes)
    if batch > total:
        raise ValueError(f"A batch of {batch} rows would use some of the {total} training rows twice")
    share = batch // world
    first = step * batch + rank * share
    places = []
    for row in range(first, first + share):
        row %= total
        file = 0
        while row >= sizes[file]:
            row -= sizes[file]
            file += 1
        places.append((file, row))
    return places


# One update

def lr_at(step, total_steps, warmup, peak, final):
    """Rise linearly to the peak at step warmup-1, then follow a cosine to the final rate at the last step."""
    if step < warmup:
        return peak * (step + 1) / warmup
    span = total_steps - 1 - warmup
    progress = (step - warmup) / span if span else 1.0
    return final + (peak - final) * (1 + math.cos(math.pi * progress)) / 2


def parameter_groups(model):
    parameters = list(model.parameters())
    return [{"params": [p for p in parameters if p.ndim >= 2], "weight_decay": WEIGHT_DECAY},
            {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.0}]


def half_precision(device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def backward(model, batches, scaler, documents=False):
    """Leave the gradient of the mean loss over every target of every rank and micro-batch.

    Return that mean loss and the number of targets."""
    device = batches[0].device
    targets = int(combine([sum((rows[:, 1:] != PAD).sum().item() for rows in batches)], device)[0])
    if not targets:
        raise ValueError("The step has no target tokens")
    parallel = isinstance(model, DistributedDataParallel)
    total = 0.0
    for number, rows in enumerate(batches, 1):
        with model.no_sync() if parallel and number < len(batches) else nullcontext():
            with half_precision(device):
                loss, _ = summed_loss(model, rows, documents)
            # DDP averages over ranks, so multiply by their number to get a sum.
            scaler.scale(loss * (world_size() / targets)).backward()
        total = total + loss.detach()
    return combine([total.item()], device)[0] / targets, targets


def training_step(model, optimizer, scaler, batches, rate, documents=False):
    """Update the weights once. Return the loss, target count, gradient norm and whether fp16 overflow skipped it."""
    if batches[0].device.type != "cuda":
        raise RuntimeError("Cloud CUDA is required for every optimizer step")
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.zero_grad(set_to_none=True)
    loss, targets = backward(model, batches, scaler, documents)
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP).item()
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return loss, targets, norm, scaler.get_scale() < scale


def check_health(skipped_in_a_row, scale):
    if skipped_in_a_row > MAX_SKIPPED:
        raise RuntimeError(f"Training stopped: {skipped_in_a_row} updates in a row overflowed")
    if scale < 1:
        raise RuntimeError(f"Training stopped: the loss scale fell to {scale}")


@torch.no_grad()
def evaluate(model, sources, micro_rows, device, documents=False):
    """Measure every validation row once, shared between the ranks."""
    model.eval()
    result = {}
    for name, (rows, text_bytes) in sources.items():
        total = torch.zeros(2, dtype=torch.float64, device=device)
        for number, start in enumerate(range(0, len(rows), micro_rows)):
            if number % world_size() != rank():
                continue
            part = rows[start:start + micro_rows]
            # Padding rows keep the shape fixed for torch.compile and add nothing to the loss.
            batch = np.zeros((micro_rows, rows.shape[1]), dtype=np.int64)
            batch[:len(part)] = part
            with half_precision(device):
                loss, count = summed_loss(model, torch.from_numpy(batch).to(device), documents)
            total += torch.stack((loss, count))
        loss, count = combine(total.tolist(), device)
        if not math.isfinite(loss):
            raise RuntimeError(f"Training stopped: the {name} validation loss is not finite")
        result[name] = {"nats_per_token": loss / count}
        if text_bytes:
            result[name]["bits_per_byte"] = loss / text_bytes / math.log(2)
    model.train()
    result["mean_loss"] = sum(result[name]["nats_per_token"] for name in sources) / len(sources)
    return result


# Files

def replace_file(path, write):
    """Write to a temporary file in the same folder, then move it into place. Return the SHA-256."""
    temporary = path.with_name("partial.tmp")
    with temporary.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    with temporary.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    os.replace(temporary, path)
    return digest


def hash_path(path):
    return path.with_name(path.name + ".sha256")


def save_with_hash(path, contents):
    digest = replace_file(path, lambda stream: torch.save(contents, stream))
    replace_file(hash_path(path), lambda stream: stream.write(f"{digest}  {path.name}\n".encode()))


def is_intact(path):
    if not (path.is_file() and hash_path(path).is_file()):
        return False
    with path.open("rb") as stream:
        return hash_path(path).read_text().split()[:1] == [hashlib.file_digest(stream, "sha256").hexdigest()]


def save_checkpoint(folder, state):
    """Save the full state and keep the newest two checkpoints."""
    save_with_hash(folder / f"checkpoint-{state['step']:08d}.pt", state)
    for old in sorted(folder.glob("checkpoint-*.pt"))[:-2]:
        old.unlink()
        hash_path(old).unlink(missing_ok=True)


def newest_checkpoint(folder):
    """Return the newest intact checkpoint. Report damaged ones and set them aside."""
    for path in sorted(folder.glob("checkpoint-*.pt"), reverse=True):
        if is_intact(path):
            return path
        report(event="damaged_checkpoint_skipped", file=path.name)
        path.rename(path.with_name(path.name + ".damaged"))
    raise ValueError(f"No valid checkpoint to resume from in {folder}")


def check_recipe(saved, current):
    differences = [f"{key}: checkpoint has {saved.get(key)}, this run has {current.get(key)}"
                   for key in sorted(saved.keys() | current.keys()) if saved.get(key) != current.get(key)]
    if differences:
        raise ValueError("The checkpoint belongs to a different run. " + "; ".join(differences))


def trim_metrics(path, step):
    """Drop the lines after a step, and any half-written line, so that the resumed run can write them again."""
    kept = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            if json.loads(line)["step"] <= step:
                kept.append(line + "\n")
        except ValueError:
            pass
    replace_file(path, lambda stream: stream.write("".join(kept).encode()))


def finite(value):
    return value if math.isfinite(value) else None


# The run

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init", type=Path, help="start from the weights of this exported model")
    parser.add_argument("--init-sha256", help="the expected SHA-256 of the --init file")
    parser.add_argument("--total-steps", required=True, type=int)
    parser.add_argument("--batch-rows", required=True, type=int, help="rows per update over all GPUs")
    parser.add_argument("--micro-rows", required=True, type=int, help="rows per forward pass on one GPU")
    parser.add_argument("--peak-lr", required=True, type=float)
    parser.add_argument("--final-lr", required=True, type=float)
    parser.add_argument("--warmup-steps", required=True, type=int)
    parser.add_argument("--wall-seconds", type=float, default=math.inf,
                        help="stop this session after this time. One validation and the final files come after it")
    parser.add_argument("--stop-step", type=int, help="stop early without changing the schedule")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--checkpoint-seconds", type=float, default=1200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--compile", action="store_true")
    for name in ("layers", "width", "heads", "hidden"):
        parser.add_argument(f"--{name}", type=int, default=getattr(Config, name))
    parser.add_argument("--kv-heads", type=int, help="grouped-query attention; default: one per query head")
    parser.add_argument("--rope-theta", type=float, default=Config.rope_theta)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error("Cloud CUDA is required for all optimizer steps")
    if (args.init is None) != (args.init_sha256 is None):
        parser.error("--init and --init-sha256 must be used together")
    counts = (args.total_steps, args.batch_rows, args.micro_rows, args.eval_every, args.log_every)
    if min(counts) < 1 or not args.wall_seconds > 0 or not args.checkpoint_seconds >= 0:
        parser.error("Step, row and time settings must be positive")
    if args.stop_step is not None and args.stop_step < 1:
        parser.error("--stop-step must be positive")
    if not 0 <= args.warmup_steps < args.total_steps:
        parser.error("--warmup-steps must be below --total-steps")
    if not 0 <= args.final_lr <= args.peak_lr < math.inf or not args.peak_lr:
        parser.error("Rates must satisfy 0 <= final <= peak, with a positive peak")
    per_pass = args.micro_rows * int(os.environ.get("WORLD_SIZE", 1))
    if args.batch_rows % per_pass:
        parser.error(f"--batch-rows must be a multiple of --micro-rows times the number of GPUs ({per_pass})")
    return args


def planned_stop(args, step):
    if step >= args.total_steps:
        return "completed"
    if args.stop_step is not None and step >= args.stop_step:
        return "stop_step"
    return None


def prepare_folder(args):
    """Return the checkpoint to resume from, or None after creating an empty output folder."""
    if args.resume:
        return newest_checkpoint(args.out / "checkpoints")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError(f"The output folder is not empty. Use --resume or a fresh folder: {args.out}")
    (args.out / "checkpoints").mkdir(parents=True)
    return None


def init_weights(args, config, tokenizer_sha256):
    """Return the weights of the exported model that a new run starts from."""
    model = load_model(args.init, "cpu", args.init_sha256)
    if model.config != config:
        raise ValueError(f"The init model has another config: {model.config}, this run has {config}")
    if model.info.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError(f"The init model has another tokenizer: {model.info.get('tokenizer_sha256')}, "
                         f"the data has {tokenizer_sha256}")
    return model.state_dict()


def train(args, device):
    started = time.monotonic()
    terminated = []
    signal.signal(signal.SIGTERM, lambda *_: terminated.append(True))
    manifest, data_sha256 = on_rank0(lambda: verify_data(args.data))
    row, vocab_size, documents = data_shape(manifest)
    config = Config(vocab_size=vocab_size, context=row - 1, layers=args.layers, width=args.width, heads=args.heads,
                    hidden=args.hidden, kv_heads=args.kv_heads, rope_theta=args.rope_theta)
    passes, validation = open_data(args.data, manifest)
    sizes = [len(rows) for rows in passes]
    select_rows(0, args.batch_rows, rank(), world_size(), sizes)  # fail on a too small corpus before writing files
    recipe = {"format": "storygpt-checkpoint-v1", "data": data_sha256, "config": asdict(config),
              "total_steps": args.total_steps, "batch_rows": args.batch_rows, "peak_lr": args.peak_lr,
              "final_lr": args.final_lr, "warmup_steps": args.warmup_steps, "seed": args.seed, "betas": list(BETAS),
              "eps": EPS, "weight_decay": WEIGHT_DECAY, "clip": CLIP}
    if args.init:
        recipe["init_sha256"] = args.init_sha256
    best_path, metrics_path = args.out / "model-best.pt", args.out / "metrics.jsonl"

    # The seed sets the starting weights, unless --init does. Nothing later draws random numbers, so no generator
    # state is saved.
    torch.manual_seed(args.seed)
    model = StoryGPT(config).to(device)
    if args.init and not args.resume:
        model.load_state_dict(init_weights(args, config, tokenizer_sha256(manifest)))
    optimizer = torch.optim.AdamW(parameter_groups(model), lr=args.peak_lr, betas=BETAS, eps=EPS, fused=True)
    scaler = torch.amp.GradScaler(device.type)
    progress = {"step": 0, "tokens": 0, "best_loss": math.inf, "history": [], "skipped_steps": 0,
                "skipped_in_a_row": 0, "elapsed_seconds": 0.0,
                "seconds": {"training": 0.0, "validation": 0.0, "checkpoint": 0.0}}
    checkpoint = on_rank0(lambda: prepare_folder(args))
    if checkpoint:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        check_recipe(saved["recipe"], recipe)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        progress = {key: saved[key] for key in progress}
        del saved
        if not on_rank0(lambda: is_intact(best_path)):
            progress["best_loss"] = math.inf  # the next evaluation writes the missing file again
        on_rank0(lambda: trim_metrics(metrics_path, progress["step"]))
        report(event="resumed", file=checkpoint.name)

    if args.compile:
        model.compile()
    trained = model
    if world_size() > 1:
        trained = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
    earlier, seconds = progress["elapsed_seconds"], progress["seconds"]
    last_checkpoint, window_tokens, window_seconds = started, 0, 0.0

    def export(path, losses):
        save_with_hash(path, {"format": FORMAT, "config": asdict(config), "step": progress["step"],
                              "tokens": progress["tokens"], "validation": losses,
                              "tokenizer_sha256": tokenizer_sha256(manifest),
                              "weights": {name: value.half().cpu() for name, value in model.state_dict().items()}})

    def measure():
        began = time.monotonic()
        losses = {"step": progress["step"], "tokens": progress["tokens"],
                  **evaluate(model, validation, args.micro_rows, device, documents)}
        seconds["validation"] += time.monotonic() - began
        return losses

    def validate():
        losses = measure()
        progress["history"].append(losses)
        if losses["mean_loss"] < progress["best_loss"]:
            progress["best_loss"] = losses["mean_loss"]
            on_rank0(lambda: export(best_path, losses))
        report(event="validation", **losses)

    if args.init and not args.resume:
        validate()  # step 0: the init model stays the best one until a later loss is lower
    reason = planned_stop(args, progress["step"])
    while reason is None:
        began = time.monotonic()
        rate = lr_at(progress["step"], args.total_steps, args.warmup_steps, args.peak_lr, args.final_lr)
        places = select_rows(progress["step"], args.batch_rows, rank(), world_size(), sizes)
        rows = torch.from_numpy(np.stack([passes[file][row] for file, row in places]).astype(np.int64)).to(device)
        loss, targets, norm, skipped = training_step(trained, optimizer, scaler, rows.split(args.micro_rows), rate,
                                                     documents)
        step = progress["step"] = progress["step"] + 1
        progress["tokens"] += targets
        progress["skipped_steps"] += skipped
        progress["skipped_in_a_row"] = progress["skipped_in_a_row"] + 1 if skipped else 0
        spent = time.monotonic() - began
        seconds["training"] += spent
        window_tokens, window_seconds = window_tokens + targets, window_seconds + spent
        check_health(progress["skipped_in_a_row"], scaler.get_scale())

        if step % args.log_every == 0 or step == args.total_steps:
            line = {"step": step, "loss": finite(loss), "grad_norm": finite(norm), "rate": rate,
                    "scale": scaler.get_scale(), "skipped_steps": progress["skipped_steps"],
                    "tokens": progress["tokens"], "tokens_per_second": window_tokens / window_seconds}
            if rank() == 0:
                with metrics_path.open("a") as stream:
                    stream.write(json.dumps(line) + "\n")
            report(**line)
            window_tokens, window_seconds = 0, 0.0

        if step % args.eval_every == 0 or step == args.total_steps:
            validate()

        # Rank 0 owns the clock. A signal may reach any rank. All ranks act on the combined answer.
        now = time.monotonic()
        signalled, out_of_time, due = combine(
            [bool(terminated), rank() == 0 and now - started >= args.wall_seconds,
             rank() == 0 and now - last_checkpoint >= args.checkpoint_seconds], device, dist.ReduceOp.MAX)
        reason = planned_stop(args, step) or ("sigterm" if signalled else "wall_time" if out_of_time else None)
        if reason or due:
            progress["elapsed_seconds"] = earlier + now - started
            state = {"recipe": recipe, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), **progress}
            on_rank0(lambda: save_checkpoint(args.out / "checkpoints", state))
            last_checkpoint = time.monotonic()
            seconds["checkpoint"] += last_checkpoint - now

    # An early stop is measured for the exported file only. The history must match an uninterrupted run.
    final = progress["history"][-1] if progress["history"] else None
    if not final or final["step"] != progress["step"]:
        final = None if reason == "sigterm" else measure()
    on_rank0(lambda: export(args.out / "model-last.pt", final))
    machines = [None] * world_size()
    machine = {"gpu": torch.cuda.get_device_name(), "peak_memory_bytes": torch.cuda.max_memory_allocated()}
    if world_size() > 1:
        dist.all_gather_object(machines, machine)
    else:
        machines = [machine]
    metrics = {"stop_reason": reason, "parameters": sum(p.numel() for p in model.parameters()),
               "steps": progress["step"], "tokens": progress["tokens"], "skipped_steps": progress["skipped_steps"],
               "best_loss": finite(progress["best_loss"]), "final_validation": final,
               "session_seconds": time.monotonic() - started, "elapsed_seconds": earlier + time.monotonic() - started,
               "seconds": seconds, "gpus": machines, "compile": args.compile, "micro_rows": args.micro_rows,
               "recipe": recipe, "history": progress["history"]}
    on_rank0(lambda: replace_file(args.out / "metrics.json",
                                  lambda stream: stream.write((json.dumps(metrics, indent=2) + "\n").encode())))
    report(event="finished", stop_reason=reason, steps=progress["step"])


def main():
    args = parse_args()
    try:
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        if int(os.environ.get("WORLD_SIZE", 1)) > 1:
            dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
        train(args, device)
        if dist.is_initialized():
            dist.destroy_process_group()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # a normal exit can wait forever in GPU teardown while the other rank waits for this one


if __name__ == "__main__":
    main()
