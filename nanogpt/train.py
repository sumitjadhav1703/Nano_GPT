"""Budget-matched pretraining, bigram baseline and supervised adaptation."""

import argparse
import fcntl
import hashlib
import io
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import torch
from torch.nn import functional as F

from model import build_model, decode, encode, EXPECTED

CONFIG = {"block_size": 256, "n_embd": 128, "n_head": 4, "n_layer": 4, "dropout": 0.2}
SEED = 1337
BATCH = 16


def read_split(folder, name, manifest):
    data = (folder / f"{name}.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["splits"][name]["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {name}")
    return [json.loads(row) for row in data.splitlines()]


def continuation_parts(story):
    opening = story[:48].rsplit(" ", 1)[0] or story[:48]
    return opening, story[len(opening):]


def make_batch(stories, rng, device, *, sft=False):
    context = CONFIG["block_size"]
    inputs, targets = [], []
    for _ in range(BATCH):
        story = stories[torch.randint(len(stories), (), generator=rng).item()]
        if sft:
            opening, response = continuation_parts(story)
            prefix = encode(f"Continue: {opening}\nStory:")
            tokens = (prefix + encode(response))[:context + 1]
            x, y = tokens[:-1], tokens[1:]
            y[:len(prefix) - 1] = [-100] * (len(prefix) - 1)
            pad = context - len(x)
            inputs.append(x + [0] * pad)
            targets.append(y + [-100] * pad)
        else:
            tokens = encode(story)
            start = torch.randint(len(tokens) - context, (), generator=rng).item()
            window = tokens[start:start + context + 1]
            inputs.append(window[:-1])
            targets.append(window[1:])
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device)


def loss_for(model, batch):
    x, y = batch
    logits, _ = model(x)
    return F.cross_entropy(logits.transpose(1, 2), y)


@torch.inference_mode()
def evaluate(model, stories, device, seed, *, sft=False):
    rng = torch.Generator().manual_seed(seed)
    model.eval()
    losses = [loss_for(model, make_batch(stories, rng, device, sft=sft)).item()
              for _ in range(16)]
    model.train()
    return sum(losses) / len(losses)


def save(path, contents):
    tmp = path.with_suffix(".tmp")
    torch.save(contents, tmp)
    tmp.replace(path)


def write_text(path, contents):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, document):
    write_text(path, json.dumps(document, indent=2) + "\n")


def checkpoint_paths(folder):
    pointer = folder / "checkpoint.json"
    if not pointer.exists():
        return folder / "best.pt", folder / "last.pt"
    committed = json.loads(pointer.read_text())
    if committed.get("version") != 1:
        raise ValueError(f"Unsupported checkpoint pointer: {pointer}")
    files = []
    for kind in ("best", "last"):
        filename = committed.get(kind)
        if not isinstance(filename, str) or not re.fullmatch(rf"{kind}-[0-9a-f]{{32}}\.pt", filename):
            raise ValueError(f"Invalid committed {kind} checkpoint: {pointer}")
        path = folder / "checkpoints" / filename
        if not path.is_file():
            raise ValueError(f"Missing committed {kind} checkpoint: {path}")
        files.append(path)
    return tuple(files)


def commit_checkpoint(folder, last, improved_best, previous_best):
    generation = uuid4().hex
    directory = folder / "checkpoints"
    directory.mkdir(exist_ok=True)
    best_path = directory / f"best-{generation}.pt"
    last_path = directory / f"last-{generation}.pt"
    if improved_best is not None:
        save(best_path, improved_best)
    elif previous_best.parent == directory:
        best_path = previous_best
    else:
        shutil.copyfile(previous_best, best_path)
    save(last_path, last)
    write_json(folder / "checkpoint.json",
               {"version": 1, "best": best_path.name, "last": last_path.name})
    return best_path


def export_checkpoints(folder):
    for source, name in zip(checkpoint_paths(folder), ("best.pt", "last.pt")):
        target = folder / name
        if source != target:
            temporary = target.with_suffix(".export")
            shutil.copyfile(source, temporary)
            temporary.replace(target)


def validate_pair(best, last, signature):
    if last["signature"] != signature or any(best.get(key) != value
                                             for key, value in signature.items()):
        raise ValueError("Resume artifacts do not match this run")
    history = last["history"]
    if not history:
        raise ValueError("Resume checkpoint has no validation history")
    selection = min(history, key=lambda item: item["validation_loss"])
    if (history[-1]["step"] != last["step"] or best["step"] != selection["step"]
            or last["best"] != selection["validation_loss"] or not math.isfinite(last["best"])):
        raise ValueError("Inconsistent best and last checkpoint pair")


def load_best(path):
    if path.is_dir():
        path, _ = checkpoint_paths(path)
    return path, torch.load(path, map_location="cpu", weights_only=True)


def load_initial(path, parent_manifest):
    if path.is_dir():
        path, _ = checkpoint_paths(path)
    payload = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if (checkpoint.get("mode") != "gpt" or checkpoint.get("config") != CONFIG
            or checkpoint.get("source_sha256") != EXPECTED["gpt.py"][0]
            or checkpoint.get("data") != parent_manifest):
        raise ValueError("Initialization requires a GPT checkpoint matching its parent manifest and source")
    return checkpoint, hashlib.sha256(payload).hexdigest()


def test_loss(model, data, manifest, device, sft):
    loss = evaluate(model, read_split(data, "test", manifest), device, SEED + 2, sft=sft)
    if not math.isfinite(loss):
        raise ValueError("Test loss is not finite")
    return loss


def test_metric(model, data, manifest, device, sft):
    loss = test_loss(model, data, manifest, device, sft)
    if sft:
        return {"test_answer_loss_nats": loss}
    return {"test_bits_per_byte": loss / math.log(2)}


def evaluate_only(checkpoint, data, out, device):
    manifest = json.loads((data / "manifest.json").read_text())
    path, best = load_best(checkpoint)
    mode = best["mode"]
    if mode not in {"gpt", "bigram", "sft"}:
        raise ValueError(f"Unsupported mode for evaluation: {mode}")
    source = "bigram.py" if mode == "bigram" else "gpt.py"
    if (best["data"] != manifest or best["config"] != CONFIG or best["seed"] != SEED
            or best["batch_size"] != BATCH or best["source_sha256"] != EXPECTED[source][0]):
        raise ValueError("Evaluation checkpoint does not match the corpus or model recipe")
    model = build_model(CONFIG, device, baseline=mode == "bigram")
    model.load_state_dict(best["weights"], strict=True)
    started = time.monotonic()
    loss = test_loss(model, data, manifest, device, mode == "sft")
    outcome = {"checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "checkpoint_step": best["step"], "mode": mode, "size": best["size"],
               "objective": "answer_only" if mode == "sft" else "next_byte",
               "dataset_revision": manifest["revision"], "loss_nats": loss,
               "test_seed": SEED + 2, "evaluation_seconds": round(time.monotonic() - started, 2),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    if mode != "sft":
        outcome["test_bits_per_byte"] = loss / math.log(2)
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / "evaluation.json", outcome)
    print(json.dumps(outcome), flush=True)
    return outcome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["gpt", "bigram", "sft"], default="gpt")
    parser.add_argument("--size", choices=["small", "large"], default="large")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--warm-start", type=Path, metavar="GPT_CHECKPOINT",
                        help="Start a new GPT training stage from weights with a fresh optimizer")
    parser.add_argument("--parent-manifest", type=Path,
                        help="Explicit parent corpus manifest for GPT warm starts or SFT across corpora")
    parser.add_argument("--validation-data", type=Path,
                        help="Use a separate verified data directory for checkpoint selection")
    parser.add_argument("--validation-split", type=str,
                        help="Named split from --validation-data")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--final-test", action="store_true",
                        help="Report test loss only after model decisions are frozen")
    parser.add_argument("--evaluate-only", type=Path, metavar="CHECKPOINT_OR_RUN",
                        help="Score a saved checkpoint without updating the training run")
    args = parser.parse_args()
    if args.steps < 1 or args.eval_every < 1:
        parser.error("steps and eval intervals must be positive")
    if bool(args.validation_data) != bool(args.validation_split):
        parser.error("--validation-data and --validation-split must be specified together")
    if args.validation_split and not re.fullmatch(r"dev-[a-z0-9-]+", args.validation_split):
        parser.error("external validation requires a dev-* split")
    if args.warm_start and (args.mode != "gpt" or not args.parent_manifest):
        parser.error("--warm-start requires GPT mode and --parent-manifest")
    if args.parent_manifest and not (args.warm_start or args.init):
        parser.error("--parent-manifest requires --warm-start or --init")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. Run this in a Kaggle or Colab GPU notebook.")
    device = torch.device("cuda")
    if args.evaluate_only is not None:
        if args.resume or args.final_test or args.init or args.warm_start or args.validation_data:
            parser.error("--evaluate-only cannot be combined with training options")
        evaluate_only(args.evaluate_only, args.data, args.out, device)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"A training process already owns {args.out}\n")
        train_run(args, parser, device)


def train_run(args, parser, device):
    sft = args.mode == "sft"
    baseline = args.mode == "bigram"
    if sft != bool(args.init):
        parser.error("--init is required for SFT and only supported for SFT")
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    manifest = json.loads((args.data / "manifest.json").read_text())
    signature = {"config": CONFIG, "mode": args.mode, "size": args.size,
                 "batch_size": BATCH, "seed": SEED, "data": manifest,
                 "source_sha256": EXPECTED["bigram.py" if baseline else "gpt.py"][0]}
    initial = None
    if sft or args.warm_start:
        parent_manifest = json.loads(args.parent_manifest.read_text()) if args.parent_manifest else manifest
        initial, signature["init_sha256"] = load_initial(args.init if sft else args.warm_start,
                                                        parent_manifest)
        if args.parent_manifest:
            signature["init_step"] = initial["step"]
    validation_data, validation_manifest, validation_split = args.data, manifest, "validation"
    if args.validation_data:
        validation_data, validation_split = args.validation_data, args.validation_split
        validation_manifest = json.loads((validation_data / "manifest.json").read_text())
        signature["validation"] = {"split": validation_split,
                                   **validation_manifest["splits"][validation_split]}
    best_path, last_path = checkpoint_paths(args.out)
    start, best_loss, history = 0, math.inf, []
    metrics_path = args.out / "metrics.json"
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        validate_pair(best, state, signature)
        start, best_loss, history = state["step"], state["best"], state["history"]
        if args.steps < start:
            parser.error("--steps must be at least the completed step count")
    elif last_path.exists() or best_path.exists():
        parser.error("Output already exists. Use --resume or a fresh directory")

    train = read_split(args.data, f"train-{args.size}", manifest)
    validation = read_split(validation_data, validation_split, validation_manifest)
    model = build_model(CONFIG, device, baseline=baseline)
    if args.resume:
        if args.steps == start:
            if metrics_path.exists():
                metrics = json.loads(metrics_path.read_text())
            else:
                metrics = {}
            if state.get("session_metrics") and metrics.get("completed_steps") != start:
                finish_run(args, model, best, state, manifest, device)
            elif args.final_test:
                model.load_state_dict(best["weights"], strict=True)
                if sft:
                    metrics.pop("test_bits_per_byte", None)
                metrics.update(test_metric(model, args.data, manifest, device, sft))
                write_json(metrics_path, metrics)
                print(json.dumps({key: value for key, value in metrics.items() if key != "history"}))
            export_checkpoints(args.out)
            return
    elif initial is not None:
        model.load_state_dict(initial["weights"], strict=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4 if sft else 3e-4)
    if args.resume:
        model.load_state_dict(state["weights"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        rng.set_state(state["batch_rng"])
    training_seconds, evaluation_seconds = 0.0, 0.0
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.monotonic()
    segment_started = started
    for step in range(start + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, make_batch(train, rng, device, sft=sft))
        loss.backward()
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            torch.cuda.synchronize(device)
            evaluation_started = time.monotonic()
            training_seconds += evaluation_started - segment_started
            val = evaluate(model, validation, device, SEED + 1, sft=sft)
            evaluation_seconds += time.monotonic() - evaluation_started
            if not math.isfinite(val):
                raise RuntimeError("Validation loss is not finite")
            weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            improved_best = None
            if val < best_loss:
                best_loss = val
                improved_best = dict(signature, weights=weights, step=step)
            measurement = {"step": step, "train_batch_loss": loss.item(), "validation_loss": val}
            history.append(measurement)
            print(json.dumps(measurement), flush=True)
            session = {"gpu": torch.cuda.get_device_name(device),
                       "session_seconds": round(time.monotonic() - started, 2),
                       "training_steps": step - start, "training_seconds": round(training_seconds, 3),
                       "steps_per_second": round((step - start) / training_seconds, 3),
                       "validation_seconds": round(evaluation_seconds, 3),
                       "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device)}
            state = {"signature": signature, "weights": weights, "optimizer": optimizer.state_dict(),
                     "step": step, "best": best_loss, "history": history, "batch_rng": rng.get_state(),
                     "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                     "session_metrics": session}
            best_path = commit_checkpoint(args.out, state, improved_best, best_path)
            segment_started = time.monotonic()

    best = torch.load(best_path, map_location="cpu", weights_only=True)
    finish_run(args, model, best, state, manifest, device)
    export_checkpoints(args.out)


def finish_run(args, model, best, state, manifest, device):
    sft = args.mode == "sft"
    model.load_state_dict(best["weights"], strict=True)
    metrics = {"mode": args.mode, "size": args.size,
               "parameters": sum(p.numel() for p in model.parameters()),
               "best_step": best["step"], "best_validation_loss": state["best"],
               "completed_steps": state["step"], "history": state["history"],
               **state["session_metrics"]}
    metrics.update({key: best[key] for key in ("init_sha256", "init_step", "validation") if key in best})
    if args.final_test:
        metrics.update(test_metric(model, args.data, manifest, device, sft))
    model.eval()
    prefix = "Once upon a time" if not sft else "Continue: Once upon a time\nStory:"
    with torch.inference_mode():
        torch.manual_seed(SEED)
        prompt = torch.tensor([encode(prefix)], device=device)
        generated = model.generate(prompt, max_new_tokens=120)[0, prompt.size(1):]
    write_text(args.out / "sample.txt", prefix + decode(generated.tolist()))
    write_json(args.out / "metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}))


if __name__ == "__main__":
    main()
