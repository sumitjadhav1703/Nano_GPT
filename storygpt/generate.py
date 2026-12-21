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
PLAN = "\nPlan:"  # opens the event plan at the end of the request, in training and here
MAX_PLAN_TOKENS = 100
MAX_REQUEST_TOKENS = 192  # leaves 318 of 512 tokens, enough for a 200-word story


@dataclass(frozen=True)
class Sampler:
    """Temperature 0 always takes the most likely token.

    Guidance above 1 strengthens what the request changes. It compares the request with the neutral one, or with none.
    With `plan` the model first writes a short event plan. Only a model trained on plans can do that.
    """

    temperature: float = 0.8
    top_p: float = 0.95
    guidance: float = 1.0
    neutral: str | None = None
    plan: bool = False

    def __post_init__(self):
        if not (math.isfinite(self.temperature) and self.temperature >= 0 and 0 < self.top_p <= 1):
            raise ValueError("Temperature must be zero or more, and top_p must be above 0 and at most 1")
        if not (math.isfinite(self.guidance) and self.guidance >= 0):
            raise ValueError("Guidance must be zero or more")


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: list  # story token IDs, without the end token
    stop_reason: str  # "end" or "length"
    plan: str | None = None


def next_tokens(logits, sampler, generator, stop=END):
    """Choose one token per row of logits with shape (batch, vocabulary). `stop` is the only control token allowed."""
    logits = logits.float().clone()
    logits[:, [token for token in (PAD, REQUEST, STORY, END) if token != stop]] = -torch.inf
    if sampler.temperature == 0:
        return logits.argmax(-1)
    # With the best score at zero, a tiny temperature cannot overflow to infinity.
    logits = (logits - logits.amax(-1, keepdim=True)).double() / sampler.temperature
    odds, order = logits.softmax(-1).sort(descending=True, stable=True)
    # Drop a token once the more likely ones already reach top_p. The first token always stays.
    odds[odds.cumsum(-1) - odds >= sampler.top_p] = 0
    return order.gather(1, torch.multinomial(odds, 1, generator=generator)).squeeze(1)


def _continue(model, prompt, plain, sampler, generator, samples, limit, stop):
    """Sample until the stop token. `plain` is the prompt that guidance compares with. Returns [(tokens, stopped)]."""
    device = next(model.parameters()).device
    cache, plain_cache = model.new_cache(), model.new_cache()
    tokens = torch.tensor([prompt] * samples, device=device)
    plain_tokens = plain and torch.tensor([plain] * samples, device=device)
    written, stopped = [[] for _ in range(samples)], [False] * samples
    for _ in range(limit):
        logits = model(tokens, cache)[:, -1]
        if plain:
            base = model(plain_tokens, plain_cache)[:, -1].float().log_softmax(-1)
            logits = base + sampler.guidance * (logits.float().log_softmax(-1) - base)
        chosen = next_tokens(logits, sampler, generator, stop)
        for row, token in enumerate(chosen.tolist()):
            if token == stop:
                stopped[row] = True
            elif not stopped[row]:
                written[row].append(token)
        if all(stopped):
            break
        tokens = plain_tokens = chosen.unsqueeze(1)
    return list(zip(written, stopped))


@torch.inference_mode()
def generate(model, tokenizer, request, sampler, seed, samples=1, max_new_tokens=400):
    if samples < 1 or max_new_tokens < 1:
        raise ValueError("samples and max_new_tokens must be at least 1")
    # The same plain text as in training. An empty request becomes "no request", which training also has.
    request = fold_accents(plain_text(request or "")).strip() or None
    prompt = tokenizer.prompt(request)
    request_tokens = max(len(prompt) - 2, 0)
    if request_tokens > MAX_REQUEST_TOKENS:
        raise ValueError(f"The request has {request_tokens} tokens. The limit is {MAX_REQUEST_TOKENS}")
    generator = torch.Generator(next(model.parameters()).device).manual_seed(seed)
    # Without a request there is nothing to strengthen and nothing to plan.
    plain = tokenizer.prompt(sampler.neutral) if sampler.guidance != 1 and request else None

    def write(prompt, count, plan=None):
        limit = min(max_new_tokens, model.config.context - max(len(prompt), len(plain or [])))
        return [Generation(tokenizer.decode(story), story, "end" if done else "length", plan)
                for story, done in _continue(model, prompt, plain, sampler, generator, count, limit, END)]

    if not (sampler.plan and request):
        return write(prompt, samples)
    # The plan needs no guidance. Plans differ in length, so each story gets a pass of its own.
    opened = tokenizer.prompt(request + PLAN)[:-1]
    plans = _continue(model, opened, None, sampler, generator, samples, MAX_PLAN_TOKENS, STORY)
    return [write([*opened, *plan, STORY], 1, tokenizer.decode(plan).strip())[0] for plan, _ in plans]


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
