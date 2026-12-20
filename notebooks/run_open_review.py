"""Evaluate frozen byte targets and export a private randomized review sheet."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import string
import sys
import tempfile
import time

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanogpt"))

import compare
from model import build_model, encode, EXPECTED
from prepare import DATASET, RUN_01_REVISION
from prepare_open import DEV_COUNT, SOURCES, file_sha256, identity
import train

EVAL_SEEDS = {"tiny": train.SEED + 1, "simple": train.SEED + 2}


def model_arg(argument):
    name, sep, path = argument.partition("=")
    if not sep or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not path:
        raise argparse.ArgumentTypeError("use NAME=CHECKPOINT_OR_RUN")
    return name, Path(path)


def sampler_arg(argument):
    name, sep, sampler = argument.partition("=")
    if not sep or sampler not in compare.SAMPLERS:
        raise argparse.ArgumentTypeError("use NAME=original or NAME=bounded")
    return name, sampler


def load_checkpoint(path, evaluation_hash, device):
    if path.is_dir():
        path, _ = train.checkpoint_paths(path)
    contents = path.read_bytes()
    checkpoint_hash = hashlib.sha256(contents).hexdigest()
    checkpoint = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
    if "signature" in checkpoint:
        run = path.parent.parent if path.parent.name == "checkpoints" else path.parent
        if not (run / "checkpoint.json").is_file():
            raise ValueError(f"No committed generation for optimizer checkpoint {path}")
        best, latest = train.checkpoint_paths(run)
        if checkpoint_hash != file_sha256(latest):
            raise ValueError(f"{path} is not the currently committed resume checkpoint")
        signature = checkpoint["signature"]
        best_checkpoint = torch.load(best, map_location="cpu", weights_only=True)
        train.validate_pair(best_checkpoint, checkpoint, signature)
    else:
        signature = checkpoint
    if (signature.get("config") != train.CONFIG or signature.get("mode") not in {"gpt", "sft"}
            or signature.get("source_sha256") != EXPECTED["gpt.py"][0]
            or signature.get("batch_size") != train.BATCH or signature.get("seed") != train.SEED
            or not isinstance(checkpoint.get("step"), int) or checkpoint["step"] <= 0):
        raise ValueError(f"Unsupported or incompatible checkpoint recipe: {path}")
    corpus = signature["data"]
    if corpus.get("schema") == "nanogpt-open-v1":
        if corpus["sources"] != SOURCES or corpus["evaluation_sha256"] != evaluation_hash:
            raise ValueError(f"Open corpus pins or evaluation manifest differ: {path}")
    elif corpus.get("dataset") != DATASET or corpus.get("revision") != RUN_01_REVISION:
        raise ValueError(f"Unknown original training corpus: {path}")
    model = build_model(train.CONFIG, device)
    model.load_state_dict(checkpoint["weights"], strict=True)
    if not all(torch.isfinite(tensor).all().item() for tensor in model.state_dict().values()):
        raise ValueError(f"Non-finite model state: {path}")
    details = {"mode": signature["mode"], "step": checkpoint["step"], "sha256": checkpoint_hash,
               "training_manifest_sha256": hashlib.sha256(json.dumps(corpus, sort_keys=True).encode()).hexdigest()}
    for name in ("init_sha256", "init_step"):
        if name in signature:
            details[name] = signature[name]
    return model.eval(), details


def opening_prompt(opening, mode, prompt_format):
    return f"Continue: {opening}\nStory:" if mode == "sft" or prompt_format == "instruction" else opening


@torch.inference_mode()
def reference_loss(model, stories, mode, prompt_format, device):
    """Teacher force identical 128-byte targets after each model's serving prompt."""
    total_loss, targets = 0.0, 0
    model.eval()
    for first in range(0, len(stories), train.BATCH):
        examples = []
        for story in stories[first: first + train.BATCH]:
            opening, response = train.continuation_parts(story)
            prefix = encode(opening_prompt(opening, mode, prompt_format))
            continuation = encode(response)[:compare.NEW_BYTES]
            if not prefix or len(continuation) != compare.NEW_BYTES:
                raise ValueError("Final story does not support the frozen continuation target")
            ids = prefix + continuation
            if len(ids) > train.CONFIG["block_size"] + 1:
                raise ValueError("Final evaluation example exceeds model context")
            labels = [-100] * (len(prefix) - 1) + continuation
            examples.append((ids[:-1], labels))
        width = max(len(x) for x, _ in examples)
        x = torch.tensor([ids + [0] * (width - len(ids)) for ids, _ in examples], device=device)
        y = torch.tensor([ids + [-100] * (width - len(ids)) for _, ids in examples], device=device)
        logits, _ = model(x)
        total_loss += F.cross_entropy(logits.transpose(1, 2), y, reduction="sum").item()
        targets += len(examples) * compare.NEW_BYTES
    return total_loss / targets


def load_prompts(path):
    payload = path.read_bytes()
    rows = json.loads(payload)
    if not isinstance(rows, list) or len(rows) != 30:
        raise ValueError("Freeze exactly 30 prompts")
    ids, openings, seeds = set(), set(), set()
    for row in rows:
        identifier, opening, seed = row["id"], row["opening"], row["seed"]
        if (not isinstance(identifier, (int, str)) or not str(identifier)
                or str(identifier) in ids or not isinstance(opening, str) or not opening.strip()
                or identity(opening) in openings or not isinstance(seed, int)
                or not 0 <= seed < 2**63 or seed in seeds
                or len(encode(opening_prompt(opening, "sft", "instruction"))) > train.CONFIG["block_size"]):
            raise ValueError("Invalid, duplicate, or over-context frozen prompt")
        ids.add(str(identifier))
        openings.add(identity(opening))
        seeds.add(seed)
    return rows, hashlib.sha256(payload).hexdigest()


def load_evaluation(folder, phase):
    path = folder / "manifest.json"
    payload = path.read_bytes()
    manifest = json.loads(payload)
    if manifest.get("schema") != "nanogpt-open-v1" or manifest.get("sources") != SOURCES:
        raise ValueError("Evaluation manifest does not match pinned open story corpora")
    splits = {source: train.read_split(folder, f"{phase}-{source}", manifest) for source in SOURCES}
    if any(len(stories) != DEV_COUNT for stories in splits.values()):
        raise ValueError("Wrong number of held-out stories")
    return splits, hashlib.sha256(payload).hexdigest()


def run(args, device):
    prompts, prompt_hash = load_prompts(args.prompts)
    splits, evaluation_hash = load_evaluation(args.evaluation, args.phase)
    details, raw = {}, {}
    losses_by_checkpoint = {}
    for name, path in args.model:
        print(f"Evaluating {name} ({args.phase}, {args.format})", flush=True)
        model, info = load_checkpoint(path, evaluation_hash, device)
        checkpoint_hash = info["sha256"]
        evaluation_seconds = 0.0
        if checkpoint_hash not in losses_by_checkpoint:
            started = time.monotonic()
            loss = {}
            for source, stories in splits.items():
                if args.phase == "final":
                    nats = reference_loss(model, stories, info["mode"], args.format, device)
                else:
                    nats = train.evaluate(model, stories, device, EVAL_SEEDS[source])
                if not math.isfinite(nats):
                    raise ValueError("Non-finite evaluation loss")
                loss[source] = nats / math.log(2)
            losses_by_checkpoint[checkpoint_hash] = loss
            evaluation_seconds = round(time.monotonic() - started, 3)
        loss = losses_by_checkpoint[checkpoint_hash]
        info.update(bits_per_byte=loss, mean_bits_per_byte=sum(loss.values()) / len(loss),
                    evaluation_seconds=evaluation_seconds)
        started = time.monotonic()
        model.eval()
        samples = {}
        sampler = args.sampler.get(name, "original")
        for row in prompts:
            seed = row["seed"]
            prefix = opening_prompt(row["opening"], info["mode"], args.format)
            sample = compare.generate(model, prefix, device, seed, sampler=sampler)
            if len(sample) != compare.NEW_BYTES:
                raise ValueError("Sampler returned the wrong number of generated bytes")
            samples[str(row["id"])] = compare.utf8_diagnostics(sample)
        info.update(sampler=sampler, generation_seconds=round(time.monotonic() - started, 3),
                    malformed_utf8=sum(item["malformed_sequences"] > 0 for item in samples.values()),
                    truncated_utf8=sum(item["truncated_bytes"] > 0 for item in samples.values()))
        details[name], raw[name] = info, samples
        del model
    labels = string.ascii_uppercase[:len(details)]
    key = {}
    rng = random.SystemRandom()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".private-review-", dir=args.out.parent) as staging:
        folder = Path(staging) / "review"
        folder.mkdir()
        with (folder / "blind-review.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "opening", *labels])
            for row in prompts:
                identifier = str(row["id"])
                order = list(details)
                rng.shuffle(order)
                key[identifier] = dict(zip(labels, order, strict=True))
                texts = [bytes.fromhex(raw[name][identifier]["bytes_hex"]).decode("utf-8", errors="replace")
                         for name in order]
                writer.writerow([identifier, row["opening"], *texts])
        train.write_json(folder / "answer-key.json", key)
        train.write_json(folder / "raw.json", raw)
        metric = {"phase": args.phase, "format": args.format, "device": torch.cuda.get_device_name(device),
                  "target": "reference_128_bytes" if args.phase == "final" else "seeded_raw_next_byte",
                  "original_sampler": all(info["sampler"] == "original" for info in details.values()),
                  "generated_bytes": compare.NEW_BYTES,
                  "prompts_sha256": prompt_hash, "evaluation_manifest_sha256": evaluation_hash,
                  "models": details,
                  "files": {name: file_sha256(folder / name)
                            for name in ("blind-review.csv", "answer-key.json", "raw.json")}}
        train.write_json(folder / "metrics.json", metric)
        folder.rename(args.out)
    print(json.dumps(metric), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=model_arg, action="append", required=True)
    parser.add_argument("--sampler", type=sampler_arg, action="append", default=[],
                        help="Override a named model's sampler. Defaults to original.")
    parser.add_argument("--format", choices=("intended", "instruction"), default="intended")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--phase", choices=("dev", "final"), required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh private output directory")
    names = {name for name, _ in args.model}
    if len(args.model) > 26 or len(names) != len(args.model):
        parser.error("supply up to 26 models with distinct names")
    samplers = dict(args.sampler)
    if len(samplers) != len(args.sampler) or not samplers.keys() <= names:
        parser.error("supply at most one sampler for each supplied model name")
    args.sampler = samplers
    if args.phase == "final" and (len(args.model) != 2 or args.format != "intended"):
        parser.error("final release review requires two models in their intended format")
    if not torch.cuda.is_available():
        parser.error("use a cloud CUDA runtime")
    run(args, torch.device("cuda"))


if __name__ == "__main__":
    main()
