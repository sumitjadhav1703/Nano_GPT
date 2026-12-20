"""Export private blind story reviews or fixed pretraining completion diagnostics."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import unicodedata

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nanogpt"))

from story_generation import LIVE_LEGACY_SHA256, STORY_CONTEXT, generate_legacy, generate_story, load_checkpoint
from train_story import STORY_END, story_prompt


REQUEST_SHA256 = {
    "dev": "419b146aa9d01b2d8c3a835cd8e7b7b28cff760f97a0a4e3e8643a0bc2e8bfbd",
    "final": "09ad6c63db7e432cc2fe2a5bfc85ec1e17cf5f9f94a7eb9f4756d725571dfbe2",
}
_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")


def _identity(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def load_inputs(path, phase, completion, expected_sha256=None):
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    expected = expected_sha256 if completion else REQUEST_SHA256[phase]
    if digest != expected:
        raise ValueError("Input SHA-256 does not match the frozen evaluation set")
    rows = json.loads(payload)
    if not isinstance(rows, list) or not rows or len(rows) > 120:
        raise ValueError("Expected a frozen list of 1 to 120 input rows")
    if not completion and len(rows) != {"dev": 60, "final": 120}[phase]:
        raise ValueError("Unexpected request count for the chosen review phase")

    field = "opening" if completion else "request"
    seen_ids, seen_text, seen_seeds = set(), set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected input rows to be objects")
        identifier, text, seed = row.get("id"), row.get(field), row.get("seed")
        if (type(identifier) not in (int, str) or not str(identifier).strip()
                or str(identifier) in seen_ids or type(seed) is not int
                or not 0 <= seed < 2**63 or seed in seen_seeds
                or not isinstance(text, str) or not text.strip() or STORY_END in text
                or _identity(text) in seen_text):
            raise ValueError("Invalid or duplicated input ID, text, or seed")
        prefix = text if completion else story_prompt(text)
        if len(prefix.encode("utf-8")) >= STORY_CONTEXT:
            raise ValueError("Input prefix reaches or exceeds the story context")
        seen_ids.add(str(identifier))
        seen_text.add(_identity(text))
        seen_seeds.add(seed)
    return rows, digest


def check_constraints(text, constraints):
    word_count = len(_WORD.findall(text))
    paragraphs = [item for item in re.split(r"\n[ \t]*\n", text.strip()) if item.strip()]
    normalized = _identity(text)
    counts = {}
    for term in constraints["required_terms"]:
        phrase = re.escape(_identity(term))
        counts[term] = len(re.findall(rf"(?<!\w){phrase}(?!\w)", normalized))
    exact = constraints.get("exact_term_counts", {})
    result = {
        "word_count": word_count,
        "word_budget_met": constraints["word_min"] <= word_count <= constraints["word_max"],
        "paragraph_count": len(paragraphs),
        "paragraph_count_met": "paragraph_count" not in constraints or len(paragraphs) == constraints["paragraph_count"],
        "term_counts": counts,
        "terms_met": all(count == exact[term] if term in exact else count > 0 for term, count in counts.items()),
    }
    return result


def diagnose(result, row, *, completion):
    valid_utf8 = result.malformed_sequences == 0 and result.truncated_bytes == 0
    receipt = {
        "id": row["id"], "seed": row["seed"], "raw_hex": result.raw.hex(), "raw_byte_count": len(result.raw),
        "text": result.text, "stop_reason": result.stop_reason, "end_marker": result.stop_reason == "end_marker",
        "byte_cap": result.byte_cap, "generation_seconds": result.seconds, "valid_utf8": valid_utf8,
        "malformed_sequences": result.malformed_sequences, "truncated_bytes": result.truncated_bytes,
        "assistant_chatter": result.assistant_chatter,
    }
    if completion:
        receipt["continuation_words"] = len(_WORD.findall(result.text)) if result.text is not None else None
        receipt["whole_story_words"] = (
            len(_WORD.findall(row["opening"] + result.text)) if result.text is not None else None
        )
        receipt["valid_marked_completion"] = bool(receipt["end_marker"] and result.text and result.text.strip())
        receipt["valid_marked_completion_in_word_budget"] = (
            receipt["valid_marked_completion"] and 100 <= receipt["whole_story_words"] <= 200
        )
    else:
        checks = check_constraints(result.text, row["constraints"]) if result.text is not None else None
        receipt["checks"] = checks
        receipt["automatic_pass"] = bool(
            receipt["end_marker"] and checks and checks["word_budget_met"] and checks["paragraph_count_met"]
            and checks["terms_met"]
        )
    return receipt


def _anonymous_text(receipt):
    if receipt["assistant_chatter"]:
        return "[Assistant or prompt chatter]"
    if not receipt["valid_utf8"]:
        return "[Invalid UTF-8]"
    return receipt["text"]


def write_outputs(out, rows, raw, metrics, completion):
    rng = random.SystemRandom()
    aliases = [chr(ord("A") + index) for index in range(len(raw))]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "review"
        stage.mkdir(mode=0o700)
        answer_key = {}
        field = "opening" if completion else "request"
        metadata = ["id", field] if completion else ["id", field, "stratum", "group", "constraints"]
        with (stage / "blind-review.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*metadata, *aliases])
            writer.writeheader()
            for index, row in enumerate(rows):
                names = list(raw)
                rng.shuffle(names)
                key = dict(zip(aliases, names, strict=True))
                answer_key[str(row["id"])] = key
                record = {name: row[name] for name in metadata}
                if not completion:
                    record["constraints"] = json.dumps(record["constraints"], ensure_ascii=False)
                writer.writerow(record | {alias: _anonymous_text(raw[name][index]) for alias, name in key.items()})
        for name, data in (("answer-key", answer_key), ("raw", raw)):
            (stage / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        metrics["output_sha256"] = {
            name: hashlib.sha256((stage / name).read_bytes()).hexdigest()
            for name in ("blind-review.csv", "answer-key.json", "raw.json")
        }
        (stage / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise ValueError("Choose a fresh output directory")
        stage.rename(out)


def load_final_arms(paths, digests, device):
    if len(paths) != 2 or list(digests.values()).count(LIVE_LEGACY_SHA256) != 1:
        raise ValueError("Final review requires one pinned story-v1 SFT finalist and the live legacy GPT")
    models = {}
    for name, path in paths.items():
        model, info = load_checkpoint(path, digests[name], device)
        expected = ("legacy-256", "gpt") if digests[name] == LIVE_LEGACY_SHA256 else ("story-v1", "sft")
        if (info["format"], info["mode"]) != expected or info["sha256"] != digests[name]:
            raise ValueError("Final review arms must be the pinned SFT finalist and live legacy GPT")
        models[name] = model, info
    return models


def run(args, device):
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("Choose a fresh output directory")
    paths, digests = dict(args.model), dict(args.model_sha256)
    if (len(paths) != len(args.model) or len(digests) != len(args.model_sha256)
            or paths.keys() != digests.keys() or not 1 <= len(paths) <= 26):
        raise ValueError("Specify a unique path and SHA-256 for each of 1 to 26 model names")
    completion = args.completion_openings is not None
    if completion and (args.phase != "dev" or not args.openings_sha256):
        raise ValueError("Completion diagnostics require development phase and a frozen openings SHA-256")
    if not completion and args.openings_sha256:
        raise ValueError("Openings SHA-256 applies only to completion diagnostics")
    final_models = load_final_arms(paths, digests, device) if args.phase == "final" else {}
    rows, digest = load_inputs(args.completion_openings if completion else args.prompts,
                              args.phase, completion, args.openings_sha256)
    raw, details = {}, {}
    for name, path in paths.items():
        model, info = final_models.pop(name) if args.phase == "final" else load_checkpoint(path, digests[name], device)
        legacy = info["format"] == "legacy-256"
        if completion and (legacy or info["mode"] != "pretrain"):
            raise ValueError("Whole-story completion diagnostics require story-v1 pretraining checkpoints")
        receipts = []
        for row in rows:
            if legacy:
                result = generate_legacy(model, row["request"], device, row["seed"], mode=info["mode"])
            else:
                prefix = row["opening"] if completion else story_prompt(row["request"])
                result = generate_story(model, prefix, device, row["seed"], args.max_new_bytes)
            receipts.append(diagnose(result, row, completion=completion))
        raw[name] = receipts
        counts = ("valid_marked_completion", "valid_marked_completion_in_word_budget") if completion else ("automatic_pass",)
        if legacy:
            prompt_format = "legacy_256_raw_rolling" if info["mode"] == "gpt" else "legacy_256_continue_rolling"
        else:
            prompt_format = "raw_opening" if completion else "request_story"
        details[name] = info | {
            "sampler": "original",
            "prompt_format": prompt_format,
            "stop_reasons": dict(Counter(row["stop_reason"] for row in receipts)),
            "invalid_utf8_outputs": sum(not row["valid_utf8"] for row in receipts),
            "malformed_outputs": sum(bool(row["malformed_sequences"]) for row in receipts),
            "truncated_outputs": sum(bool(row["truncated_bytes"]) for row in receipts),
            "assistant_chatter_outputs": sum(row["assistant_chatter"] for row in receipts),
            "generation_seconds": sum(row["generation_seconds"] for row in receipts),
        } | {count: sum(row[count] for row in receipts) for count in counts}
        del model
    write_outputs(args.out, rows, raw, {
        "phase": args.phase, "evaluation": "completion" if completion else "request",
        "input_sha256": digest, "input_count": len(rows), "story_max_new_bytes": args.max_new_bytes,
        "models": details, "device": str(device),
    }, completion)


def named_arg(argument):
    name, separator, value = argument.partition("=")
    if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not value:
        raise argparse.ArgumentTypeError("Use NAME=VALUE")
    return name, value


def model_arg(argument):
    name, value = named_arg(argument)
    return name, Path(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=model_arg, required=True)
    parser.add_argument("--model-sha256", action="append", type=named_arg, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompts", type=Path)
    inputs.add_argument("--completion-openings", type=Path)
    parser.add_argument("--openings-sha256")
    parser.add_argument("--phase", choices=("dev", "final"), required=True)
    parser.add_argument("--max-new-bytes", type=int, default=STORY_CONTEXT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.max_new_bytes <= STORY_CONTEXT:
        parser.error("--max-new-bytes must be within the 1,536-byte story context")
    if not torch.cuda.is_available():
        parser.error("Use the review runner on a cloud CUDA runtime")
    try:
        run(args, torch.device("cuda"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved private {args.phase} review artifacts.")


if __name__ == "__main__":
    main()
