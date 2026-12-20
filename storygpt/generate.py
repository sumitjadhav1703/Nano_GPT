"""Write stories with a trained model."""

from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import Path

import torch

from .checks import fold_accents
from .model import Config, StoryGPT
from .requests import plain_text
from .tokenizer import END, PAD, REQUEST, STORY

FORMAT = "storygpt-v1"
MAX_REQUEST_TOKENS = 192  # leaves 318 of 512 tokens, enough for a 200-word story


@dataclass(frozen=True)
class Sampler:
    """Temperature 0 always takes the most likely token."""

    temperature: float = 0.8
    top_p: float = 0.95

    def __post_init__(self):
        if not (math.isfinite(self.temperature) and self.temperature >= 0 and 0 < self.top_p <= 1):
            raise ValueError("Temperature must be zero or more, and top_p must be above 0 and at most 1")


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: list  # story token IDs, without the end token
    stop_reason: str  # "end" or "length"


def next_tokens(logits, sampler, generator):
    """Choose one token per row of logits with shape (batch, vocabulary)."""
    logits = logits.float().clone()
    logits[:, [PAD, REQUEST, STORY]] = -torch.inf
    if sampler.temperature == 0:
        return logits.argmax(-1)
    # With the best score at zero, a tiny temperature cannot overflow to infinity.
    logits = (logits - logits.amax(-1, keepdim=True)).double() / sampler.temperature
    odds, order = logits.softmax(-1).sort(descending=True, stable=True)
    # Drop a token once the more likely ones already reach top_p. The first token always stays.
    odds[odds.cumsum(-1) - odds >= sampler.top_p] = 0
    return order.gather(1, torch.multinomial(odds, 1, generator=generator)).squeeze(1)


@torch.inference_mode()
def generate(model, tokenizer, request, sampler, seed, samples=1, max_new_tokens=400):
    if samples < 1 or max_new_tokens < 1:
        raise ValueError("samples and max_new_tokens must be at least 1")
    # The same plain text as in training. An empty request becomes "no request", which training also has.
    prompt = tokenizer.prompt(fold_accents(plain_text(request or "")).strip() or None)
    request_tokens = max(len(prompt) - 2, 0)
    if request_tokens > MAX_REQUEST_TOKENS:
        raise ValueError(f"The request has {request_tokens} tokens. The limit is {MAX_REQUEST_TOKENS}")
    limit = min(max_new_tokens, model.config.context - len(prompt))
    device = next(model.parameters()).device
    generator = torch.Generator(device).manual_seed(seed)
    cache = model.new_cache()
    tokens = torch.tensor([prompt] * samples, device=device)
    stories, finished = [[] for _ in range(samples)], [False] * samples
    for _ in range(limit):
        chosen = next_tokens(model(tokens, cache)[:, -1], sampler, generator)
        for row, token in enumerate(chosen.tolist()):
            if token == END:
                finished[row] = True
            elif not finished[row]:
                stories[row].append(token)
        if all(finished):
            break
        tokens = chosen.unsqueeze(1)
    return [Generation(tokenizer.decode(story), story, "end" if done else "length")
            for story, done in zip(stories, finished)]


def load_model(path, device, sha256):
    """Load an exported model in float32. `model.info` holds its step, tokens and tokenizer hash."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError(f"Model file does not match the expected SHA-256: {path}")
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if saved.get("format") != FORMAT:
        raise ValueError(f"Expected a {FORMAT} model file, found {saved.get('format')}")
    try:
        model = StoryGPT(Config(**saved["config"]))
    except TypeError as error:
        raise ValueError(f"Model file has an unknown config: {error}") from error
    weights, expected = saved.pop("weights"), model.state_dict()
    if {name: value.shape for name, value in weights.items()} != {name: value.shape for name, value in expected.items()}:
        raise ValueError("Model file tensors do not match its config")
    if not all(value.isfinite().all() for value in weights.values()):
        raise ValueError("Model file has non-finite weights")
    model.load_state_dict(weights)
    model.info = saved
    return model.to(device).eval()
