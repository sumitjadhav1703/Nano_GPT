"""Export randomized base/SFT continuations with a separate answer key."""

import argparse
import csv
import json
import random
from pathlib import Path

import torch

from model import build_model, encode

NEW_BYTES = 128
SAMPLERS = ("original", "bounded")

OPENINGS = (
    "Mia found a red umbrella beside the empty bus stop.",
    "The smallest fox in the forest heard a bell under the snow.",
    "On Monday, Ravi's paper boat sailed back up the stream.",
    "A tired dragon knocked softly on the bakery door.",
    "Every morning, June counted the shells on her windowsill.",
    "A dog brought Noah a mitten that was much too small for him.",
    "A blue kite was stuck in the old apple tree.",
    "Leah opened her lunch box and found a tiny note.",
    "The farmer woke to find the gate open and a goat on the roof.",
    "A turtle waited at the edge of the pond for its friend.",
    "When the lights went out, Sara lit the small candle.",
    "A yellow bird landed on the windowsill just before the storm.",
    "Sam promised to share the last cookie with his sister.",
    "The puppy followed a trail of leaves to the front door.",
    "At the beach, Omar saw a little crab carrying a button.",
    "Nina planted a bean beside the tall fence.",
    "A child found a small key under the seat of the swing.",
    "The old clock rang just as the cat fell asleep.",
    "Will packed two apples before the long walk home.",
    "Grandma handed Rose a letter with a silver star on it.",
    "The rabbit hid its carrot when it heard a noise.",
    "Milo carried a bucket of water up the hill.",
    "A little mouse built a bridge from three sticks.",
    "At the library, Asha saw a book wiggle on the shelf.",
    "The boy could hear rain but the sky was clear.",
    "A goose and a duck both wanted the same loaf of bread.",
    "Lily put a glass jar under the leaking roof.",
    "The rabbit drew a map so its friend could find the garden.",
    "On the other side of the gate, Theo heard someone laugh.",
    "Ben waited until the last train had left the station.",
)


def load(path, expected_mode, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["mode"] != expected_mode:
        raise ValueError(f"Expected {expected_mode} checkpoint: {path}")
    model = build_model(checkpoint["config"], device)
    model.load_state_dict(checkpoint["weights"], strict=True)
    return model.eval(), checkpoint


@torch.inference_mode()
def generate(model, prefix, device, seed, *, sampler="original", block_size=256):
    torch.manual_seed(seed)
    x = torch.tensor([encode(prefix)], device=device)
    start = x.shape[1]
    if sampler == "original":
        output = model.generate(x, NEW_BYTES)
    else:
        output = x
        for _ in range(NEW_BYTES):
            logits, _ = model(output[:, -block_size:])
            values, indices = logits[:, -1].topk(20)
            choice = (values / 0.8).softmax(dim=-1).multinomial(1)
            output = torch.cat((output, indices.gather(1, choice)), dim=1)
    return bytes(output[0, start:].tolist())


def utf8_diagnostics(sample):
    malformed = 0
    truncated_bytes = 0
    remaining = sample
    while remaining:
        try:
            remaining.decode("utf-8")
            break
        except UnicodeDecodeError as error:
            if error.reason == "unexpected end of data":
                truncated_bytes = len(remaining) - error.start
                break
            malformed += 1
            remaining = remaining[error.end:]
    return {"valid": malformed == 0 and truncated_bytes == 0,
            "malformed_sequences": malformed, "truncated_bytes": truncated_bytes,
            "bytes_hex": sample.hex()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt-format", choices=["intended", "shared"], default="intended",
                        help="Shared gives both models the supervised instruction template")
    parser.add_argument("--sampler", choices=SAMPLERS, default="original",
                        help="Bounded uses temperature 0.8 and top-k 20")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base, base_info = load(args.base, "gpt", device)
    sft, sft_info = load(args.sft, "sft", device)
    if (base_info["data"] != sft_info["data"] or base_info["config"] != sft_info["config"]):
        raise ValueError("Checkpoints use different data or model configurations")
    args.out.mkdir(parents=True, exist_ok=True)
    assignment_seed = (1337 if args.prompt_format == "intended" else 1338)
    if args.sampler == "bounded":
        assignment_seed += 2
    rng = random.Random(assignment_seed)
    block_size = base_info["config"]["block_size"]
    key = {}
    diagnostics = {}
    with (args.out / "blind-review.csv").open("w", encoding="utf-8", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["id", "opening", "A", "B", "preferred", "notes"])
        for index, opening in enumerate(OPENINGS, 1):
            seed = 1900 + index
            instruction = f"Continue: {opening}\nStory:"
            base_prefix = instruction if args.prompt_format == "shared" else opening
            candidates = [
                ("base", generate(base, base_prefix, device, seed, sampler=args.sampler,
                                  block_size=block_size)),
                ("sft", generate(sft, instruction, device, seed, sampler=args.sampler,
                                 block_size=block_size)),
            ]
            rng.shuffle(candidates)
            labeled = dict(zip("AB", candidates))
            key[index] = {label: name for label, (name, _) in labeled.items()}
            diagnostics[index] = {label: utf8_diagnostics(sample)
                                  for label, (_, sample) in labeled.items()}
            samples = [sample.decode("utf-8", errors="replace") for _, sample in candidates]
            rows.writerow([index, opening, *samples, "", ""])
    (args.out / "answer-key.json").write_text(json.dumps(key, indent=2) + "\n")
    report = {"prompt_format": args.prompt_format, "sampler": args.sampler,
              "new_bytes": NEW_BYTES, "assignment_seed": assignment_seed,
              "device": str(device), "samples": diagnostics}
    (args.out / "utf8-report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
