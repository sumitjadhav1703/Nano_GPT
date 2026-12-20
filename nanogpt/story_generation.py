"""Verified inference and byte-level generation for full-story checkpoints."""

from dataclasses import dataclass
import hashlib
import io
import re
import time

import torch

from compare import NEW_BYTES, utf8_diagnostics
from model import EXPECTED, build_model
from train import BATCH, CONFIG, SEED
from train_story import PROFILES, STORY_END, load_learned


STORY_CONTEXT = 1536
END_BYTES = STORY_END.encode("utf-8")
LIVE_LEGACY_SHA256 = "eac1b71e6485e0b28355f0530232e98cacded145422625b826f9fa28bf6f270d"
LEGACY_CHECKPOINTS = {
    LIVE_LEGACY_SHA256: "gpt",
    "af9c2ca793ebd6f4837853a87180d0bf5b4bb370616e6e205c79f6373a86c883": "sft",
}
_CHATTER = re.compile(
    r"\A\s*(?:sure[,!.]?\s+(?:here|i can|i(?:'|’)ll)\b|"
    r"(?:absolutely|of course|certainly)[,!.]?\s+(?:here|i can|i(?:'|’)ll)\b|"
    r"here(?:'|’)s\s+(?:a|the|your)\s+(?:short\s+)?story\b|"
    r"here is\s+(?:a|the|your)\s+(?:short\s+)?story\b|\[/?INST\])|"
    r"(?:\A|\n)\s*(?:assistant|user|request|story)\s*:",
    re.IGNORECASE,
)


def _matches_config(value, expected):
    return isinstance(value, dict) and value.keys() == expected.keys() and all(
        type(value[key]) is type(item) and value[key] == item for key, item in expected.items()
    )


def load_checkpoint(path, expected_sha256, device):
    """Load only hash-pinned inference weights and regenerate story-v1 masks."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("An exact lowercase checkpoint SHA-256 is required")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
    checkpoint = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    if (not isinstance(checkpoint, dict) or "optimizer" in checkpoint or "signature" in checkpoint
            or checkpoint.get("source_sha256") != EXPECTED["gpt.py"][0]
            or type(checkpoint.get("step")) is not int or checkpoint["step"] < 1):
        raise ValueError("Expected a compact inference checkpoint with the pinned lecture hash")
    weights = checkpoint.get("weights")
    if not isinstance(weights, dict) or not weights or any(
        not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
        or not torch.isfinite(tensor).all().item() for tensor in weights.values()
    ):
        raise ValueError("Invalid or non-finite checkpoint weights")

    mode = checkpoint.get("mode")
    if checkpoint.get("format") == "story-v1":
        profile = checkpoint.get("profile")
        config = PROFILES.get(profile) if isinstance(profile, str) else None
        if (config is None or not _matches_config(checkpoint.get("config"), config)
                or mode not in ("pretrain", "sft")
                or checkpoint.get("story_end") != STORY_END
                or checkpoint.get("seed") != SEED
                or type(checkpoint.get("target_bytes")) is not int or checkpoint["target_bytes"] < 1):
            raise ValueError("Invalid story-v1 checkpoint configuration")
        model = build_model(config, device)
        load_learned(model, weights)
        kind = "story-v1"
    else:
        if (digest not in LEGACY_CHECKPOINTS or mode != LEGACY_CHECKPOINTS[digest]
                or not _matches_config(checkpoint.get("config"), CONFIG) or checkpoint.get("seed") != SEED
                or checkpoint.get("batch_size") != BATCH):
            raise ValueError("Checkpoint is neither story-v1 nor an allowlisted legacy baseline")
        config, profile, kind = CONFIG, None, "legacy-256"
        model = build_model(config, device)
        model.load_state_dict(weights, strict=True)

    return model.eval(), {
        "sha256": digest, "format": kind, "mode": mode, "profile": profile,
        "step": checkpoint["step"], "target_bytes": checkpoint.get("target_bytes"),
        "config": config, "source_sha256": checkpoint["source_sha256"],
    }


@dataclass(frozen=True)
class Generation:
    raw: bytes
    text: str | None
    stop_reason: str
    byte_cap: int
    seconds: float
    malformed_sequences: int
    truncated_bytes: int
    assistant_chatter: bool


def _result(raw, stop_reason, cap, started):
    content = raw.removesuffix(END_BYTES) if stop_reason == "end_marker" else raw
    diagnostics = utf8_diagnostics(content)
    text = content.decode("utf-8") if diagnostics["valid"] else None
    chatter = bool(text and _CHATTER.search(text))
    return Generation(raw, None if chatter else text, stop_reason, cap, time.monotonic() - started,
                      diagnostics["malformed_sequences"], diagnostics["truncated_bytes"], chatter)


@torch.inference_mode()
def _generate(model, prefix, device, seed, max_new_bytes, context, *, rolling=False):
    started = time.monotonic()
    prefix_bytes = prefix.encode("utf-8")
    if not prefix_bytes or END_BYTES in prefix_bytes:
        raise ValueError("Expected nonempty UTF-8 prefix without the story end marker")
    if not rolling and len(prefix_bytes) > context:
        return _result(b"", "prompt_context_limit", 0, started)
    # The last byte is a target predicted from a full context, as in training.
    remaining = context + 1 - len(prefix_bytes)
    cap = max_new_bytes if rolling else min(max_new_bytes, remaining)
    reason = "context_limit" if not rolling and cap == remaining else "byte_limit"
    rng = torch.Generator(device=device).manual_seed(seed)
    tokens = torch.tensor([list(prefix_bytes)], dtype=torch.long, device=device)
    raw = bytearray()
    for _ in range(cap):
        logits, _ = model(tokens[:, -context:] if rolling else tokens)
        choice = torch.multinomial(logits[:, -1, :].softmax(dim=-1), 1, generator=rng)
        raw.append(choice.item())
        if not rolling and raw.endswith(END_BYTES):
            reason = "end_marker"
            break
        tokens = torch.cat((tokens, choice), dim=1)
    return _result(bytes(raw), reason, cap, started)


def generate_story(model, prefix, device, seed, max_new_bytes, *, sampler="original"):
    """Sample within the 1,536-byte context, including the exact terminal marker."""
    if sampler != "original":
        raise ValueError("Only the predeclared original sampler is supported")
    if type(max_new_bytes) is not int or max_new_bytes < 1:
        raise ValueError("Expected a positive generated-byte cap")
    return _generate(model, prefix, device, seed, max_new_bytes, STORY_CONTEXT)


def generate_legacy(model, request, device, seed, *, mode):
    """Historical rolling evaluation for allowlisted 256-byte comparison models."""
    if mode not in ("gpt", "sft"):
        raise ValueError("Expected a legacy GPT or SFT mode")
    prefix = f"Continue: {request}\nStory:" if mode == "sft" else request
    return _generate(model, prefix, device, seed, NEW_BYTES, CONFIG["block_size"], rolling=True)
