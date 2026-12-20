"""Freeze and compare the released GPT with its 4,000-step Colab extension."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import re
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanogpt"))
import compare
import prepare
import torch
import train


DATA_SHA256 = "73052d622d91d216b29f111e8ce391b2bb7a19974446e2ce36a29bd1be3a9a82"
RELEASE_SHA256 = "eac1b71e6485e0b28355f0530232e98cacded145422625b826f9fa28bf6f270d"
RESUME_SHA256 = "cfe20a646ae622ac635cada7bc1d14b13b0bdb57a8839c552ed73f584e0d3509"
VALIDATION_SEED = 1338
FRESH_SEED = 1339
FRESH_COUNT = 500
OPENINGS = (
    "The baker's daughter left a warm roll for the night watchman.",
    "Ivy painted a small stone to look like a strawberry.",
    "The crossing guard heard Leo's bicycle bell ring twice.",
    "At the fair, Ruby won a fish that would not eat.",
    "The baby lamb refused to walk through the blue gate.",
    "On a windy day, Jess and her brother tried to hang the washing.",
    "Elena's snowman lost its nose while she was at school.",
    "The bus driver found a lunch bag with a lion on it.",
    "A moth landed on the page that Arlo was trying to read.",
    "The little shop ran out of candles on the night of the party.",
    "Jin woke up early to help his grandfather paint the bench.",
    "Meg saved a seat for the new girl beside the classroom window.",
    "The pony would only eat the grass on one side of the barn.",
    "Max dropped his mother's spool of thread down the stairs.",
    "At the market, Luz noticed that one orange was wrapped in paper.",
    "The twins carried a heavy basket to their neighbor's porch.",
    "In the attic, Kit found a doll with two different shoes.",
    "Fern heard a frog while she was looking for her glasses.",
    "The dentist gave Pia a sticker that would not stay on her coat.",
    "A squirrel buried its last nut in Mrs. Lake's flower pot.",
    "Yara forgot which locker held her yellow rain boots.",
    "The farm dog slept through breakfast and woke up to an empty bowl.",
    "A gust of wind blew the sign off the lemonade stand.",
    "On his first day at camp, Gus found a feather in his sleeping bag.",
    "Ada left her violin on the porch when she went inside for a snack.",
    "The postman brought two cards with the same name on them.",
    "A hedgehog came out from under the shed during the picnic.",
    "While Dot was peeling a pear, the kitchen timer rang.",
    "Mara had one coin left when she reached the apple cart.",
    "The puppet's hat fell off just before its turn to dance.",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime():
    if not torch.cuda.is_available():
        raise ValueError("This experiment requires the Colab CUDA T4 runtime")
    gpu = torch.cuda.get_device_name(0)
    if not re.search(r"\bT4\b", gpu):
        raise ValueError(f"Expected a T4, received {gpu}")
    return {"gpu": gpu, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def pair(folder, manifest, step):
    best_path, last_path = train.checkpoint_paths(folder)
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    last = torch.load(last_path, map_location="cpu", weights_only=True)
    signature = {"config": train.CONFIG, "mode": "gpt", "size": "large",
                 "batch_size": train.BATCH, "seed": train.SEED, "data": manifest,
                 "source_sha256": train.EXPECTED["gpt.py"][0]}
    train.validate_pair(best, last, signature)
    if last["step"] != step:
        raise ValueError(f"Expected committed step {step}, found {last['step']}")
    return best_path, last_path, best["step"], last["history"]


def reconstructed_baseline(args):
    if sha256(args.data / "manifest.json") != DATA_SHA256:
        raise ValueError("Training manifest differs from recovered Run 1")
    manifest = prepare.verify_cache(args.data, prepare.RUN_01_REVISION)
    best, last, best_step, history = pair(args.baseline, manifest, 3000)
    if best_step != 3000 or sha256(best) != RELEASE_SHA256 or sha256(last) != RESUME_SHA256:
        raise ValueError("Step-3,000 pair differs from the verified release")
    return manifest, best, history


def protected_story_keys(data, manifest):
    # Match the identity used by prepare.collect, regardless of formatting and case.
    return {hashlib.sha256(" ".join(story.casefold().split()).encode()).hexdigest()
            for name in manifest["splits"]
            for story in train.read_split(data, name, manifest)}


def fresh_files(args, manifest):
    fresh_manifest = args.out / "fresh-manifest.json"
    prompts_path = args.out / "prompts.json"
    prompts = [{"id": index, "opening": opening, "seed": 1900 + index}
               for index, opening in enumerate(OPENINGS, 1)]
    seen = protected_story_keys(args.data, manifest)
    if not fresh_manifest.exists():
        from datasets import load_dataset

        rows = load_dataset(prepare.DATASET, revision=prepare.RUN_01_REVISION,
                            split="validation", streaming=True)
        stories = list(prepare.collect(rows, seen.copy(), FRESH_COUNT))
        if len(stories) != FRESH_COUNT:
            raise ValueError("Source has fewer than 500 eligible fresh validation stories")
        split = prepare.write_records(args.out, "fresh-validation", stories)
        train.write_json(prompts_path, prompts)
        train.write_json(fresh_manifest,
                         {"dataset": prepare.DATASET, "revision": prepare.RUN_01_REVISION,
                          "source_split": "validation", "selection": "first_eligible_in_stream_order",
                          "training_manifest_sha256": DATA_SHA256,
                          "prompts_sha256": sha256(prompts_path),
                          "splits": {"fresh-validation": split}})
    return read_fresh(args.out, seen)


def read_fresh(folder, seen):
    fresh_manifest = folder / "fresh-manifest.json"
    manifest = read_json(fresh_manifest)
    prompts_path = folder / "prompts.json"
    stories = train.read_split(folder, "fresh-validation", manifest)
    prompts = read_json(prompts_path)
    eligible = list(prepare.collect(({"text": story} for story in stories), seen, FRESH_COUNT))
    if (manifest["dataset"] != prepare.DATASET or manifest["revision"] != prepare.RUN_01_REVISION
            or manifest["source_split"] != "validation"
            or manifest["selection"] != "first_eligible_in_stream_order"
            or manifest["training_manifest_sha256"] != DATA_SHA256
            or manifest["prompts_sha256"] != sha256(prompts_path)
            or len(stories) != FRESH_COUNT or eligible != stories
            or len(prompts) != len(OPENINGS)
            or any(prompt != {"id": index, "opening": opening, "seed": 1900 + index}
                   for index, (prompt, opening) in enumerate(zip(prompts, OPENINGS), 1))):
        raise ValueError("Frozen evaluation inputs do not match the experiment")
    return stories, prompts, sha256(fresh_manifest)


def measure(model, stories, device, seed):
    torch.cuda.synchronize(device)
    started = time.monotonic()
    loss = train.evaluate(model, stories, device, seed)
    torch.cuda.synchronize(device)
    if not math.isfinite(loss):
        raise ValueError(f"Non-finite evaluation loss with seed {seed}")
    return loss, time.monotonic() - started


def generate(model, prompts, device):
    model.eval()
    return [compare.generate(model, prompt["opening"], device, prompt["seed"],
                             sampler="original").hex() for prompt in prompts]


def frozen(args, manifest, hardware):
    baseline = read_json(args.out / "baseline.json")
    stories, prompts, fresh_sha = read_fresh(args.out, protected_story_keys(args.data, manifest))
    if (baseline["hardware"] != hardware or baseline["fresh_manifest_sha256"] != fresh_sha
            or baseline["checkpoint_sha256"] != RELEASE_SHA256
            or len(baseline["samples_hex"]) != len(prompts)
            or any(len(bytes.fromhex(sample)) != compare.NEW_BYTES for sample in baseline["samples_hex"])
            or not math.isfinite(baseline["validation_loss_nats"])
            or not math.isfinite(baseline["fresh_bits_per_byte"])):
        raise ValueError("Baseline is invalid or belongs to another runtime or corpus")
    return baseline, stories, prompts


def freeze(args, manifest, release, hardware, device):
    if (args.out / "baseline.json").exists():
        baseline, _, _ = frozen(args, manifest, hardware)
        return baseline
    stories, prompts, fresh_sha = fresh_files(args, manifest)
    model, _ = compare.load(release, "gpt", device)
    validation = train.read_split(args.data, "validation", manifest)
    validation_loss, validation_seconds = measure(model, validation, device, VALIDATION_SEED)
    fresh_loss, fresh_seconds = measure(model, stories, device, FRESH_SEED)
    baseline = {"checkpoint_sha256": RELEASE_SHA256, "hardware": hardware,
                "fresh_manifest_sha256": fresh_sha,
                "validation_seed": VALIDATION_SEED, "fresh_seed": FRESH_SEED,
                "validation_loss_nats": validation_loss, "validation_seconds": validation_seconds,
                "fresh_bits_per_byte": fresh_loss / math.log(2), "fresh_seconds": fresh_seconds,
                "sampler": "original", "new_bytes": compare.NEW_BYTES,
                "samples_hex": generate(model, prompts, device)}
    train.write_json(args.out / "baseline.json", baseline)
    return baseline


def extension_pair(folder, manifest, end_step, previous_history):
    if not (folder / "checkpoint.json").is_file():
        raise ValueError("Missing atomic checkpoint pointer in the extension run")
    best, last, best_step, history = pair(folder, manifest, end_step)
    steps = [item["step"] for item in history[len(previous_history):]]
    if (history[:len(previous_history)] != previous_history
            or steps != list(range(previous_history[-1]["step"] + 250, end_step + 1, 250))):
        raise ValueError("Extension does not share the verified history and evaluation cadence")
    return best, last, best_step, history


def gate3500(args, manifest, release_history, baseline):
    _, last, _, history = extension_pair(args.run, manifest, 3500, release_history)
    loss = history[-1]["validation_loss"]
    baseline_loss = baseline["validation_loss_nats"]
    result = {"step": 3500, "resume_sha256": sha256(last),
              "baseline_sha256": sha256(args.out / "baseline.json"),
              "validation_loss_nats": loss if math.isfinite(loss) else None,
              "baseline_validation_loss_nats": baseline_loss,
              "accepted": math.isfinite(loss) and loss <= baseline_loss,
              "history": history}
    path = args.out / "stage-3500.json"
    if path.exists() and read_json(path) != result:
        raise ValueError("The step-3,500 receipt already belongs to another run")
    if not path.exists():
        train.write_json(path, result)
    return result


def blind_files(folder, prompts, samples):
    review = io.StringIO(newline="")
    writer = csv.writer(review)
    writer.writerow(("id", "opening", "A", "B"))
    key = {}
    diagnostics = {}
    chooser = secrets.SystemRandom()
    for prompt, release_hex, candidate_hex in zip(prompts, *samples, strict=True):
        raw = {"release": bytes.fromhex(release_hex), "candidate": bytes.fromhex(candidate_hex)}
        order = chooser.sample(tuple(raw), k=2)
        writer.writerow([prompt["id"], prompt["opening"],
                         *(raw[model].decode("utf-8", errors="replace") for model in order)])
        key[str(prompt["id"])] = dict(zip(("A", "B"), order))
        diagnostics[str(prompt["id"])] = {
            model: compare.utf8_diagnostics(sample) for model, sample in raw.items()}
    train.write_text(folder / "blind-review.csv", review.getvalue())
    train.write_json(folder / "answer-key.json", key)
    train.write_json(folder / "utf8-report.json", diagnostics)
    return {model: {"malformed": sum(row[model]["malformed_sequences"] > 0
                                     for row in diagnostics.values()),
                    "truncated": sum(row[model]["truncated_bytes"] > 0
                                     for row in diagnostics.values())}
            for model in ("release", "candidate")}


def compare_run(args, manifest, release_history, baseline, stories, prompts, device):
    stage = read_json(args.out / "stage-3500.json")
    if (stage["accepted"] is not True or stage["step"] != 3500
            or stage["baseline_sha256"] != sha256(args.out / "baseline.json")):
        raise ValueError("A passing step-3,500 gate on the frozen baseline is required")
    best, last, best_step, history = extension_pair(args.run, manifest, 4000, release_history)
    through_3500 = [item for item in history if item["step"] <= 3500]
    if (through_3500 != stage["history"]
            or through_3500[-1]["validation_loss"] != stage["validation_loss_nats"]
            or stage["validation_loss_nats"] > baseline["validation_loss_nats"]
            or not all(math.isfinite(item["validation_loss"]) for item in history)):
        raise ValueError("The final run does not match the accepted step-3,500 history")
    result_path = args.out / "comparison.json"
    identity = {"candidate_checkpoint_sha256": sha256(best), "final_resume_sha256": sha256(last),
                "baseline_sha256": stage["baseline_sha256"],
                "stage_sha256": sha256(args.out / "stage-3500.json")}
    if result_path.exists():
        result = read_json(result_path)
        if (any(result[key] != value for key, value in identity.items())
                or any(sha256(args.out / name) != digest for name, digest in result["files"].items())):
            raise ValueError("The existing comparison belongs to different artifacts")
        return result
    model, _ = compare.load(best, "gpt", device)
    fresh_loss, fresh_seconds = measure(model, stories, device, FRESH_SEED)
    samples = baseline["samples_hex"], generate(model, prompts, device)
    utf8 = blind_files(args.out, prompts, samples)
    result = {**identity, "completed_steps": 4000, "candidate_best_step": best_step,
              "candidate_validation_loss_nats": min(item["validation_loss"] for item in history),
              "candidate_fresh_bits_per_byte": fresh_loss / math.log(2),
              "release_fresh_bits_per_byte": baseline["fresh_bits_per_byte"],
              "fresh_seconds": fresh_seconds, "utf8": utf8,
              "files": {name: sha256(args.out / name)
                        for name in ("blind-review.csv", "answer-key.json", "utf8-report.json")}}
    train.write_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Verified Run 1 data directory")
    parser.add_argument("--baseline", type=Path, required=True, help="Frozen step-3,000 run directory")
    parser.add_argument("--out", type=Path, required=True, help="Private experiment evidence directory")
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("freeze", help="Freeze fresh corpus and measure the release checkpoint")
    for phase in ("gate3500", "compare"):
        phases.add_parser(phase).add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        hardware = runtime()
        device = torch.device("cuda:0")
        manifest, release, release_history = reconstructed_baseline(args)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".extension.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.phase == "freeze":
                baseline = freeze(args, manifest, release, hardware, device)
                result = {key: value for key, value in baseline.items() if key != "samples_hex"}
            else:
                baseline, stories, prompts = frozen(args, manifest, hardware)
                if args.phase == "gate3500":
                    gate = gate3500(args, manifest, release_history, baseline)
                    result = {key: value for key, value in gate.items() if key != "history"}
                else:
                    result = compare_run(args, manifest, release_history, baseline, stories, prompts, device)
        print(json.dumps(result, indent=2))
        return 2 if args.phase == "gate3500" and not result["accepted"] else 0
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{args.phase}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
