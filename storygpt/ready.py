"""Fine-tune a ready-made chat model on our requests and stories, and write stories with it.

    python -m storygpt.ready --model FOLDER --data DATA --out OUT --passes 3 --wall-seconds 3000

The result is NOT trained from scratch. It continues from someone else's open model, such as SmolLM2.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from .checks import fold_accents
from .data import ROW
from .requests import FUNCTION, plain_text
from .tokenizer import END, REQUEST, STORY, StoryTokenizer
from .train import check_health, lr_at, parameter_groups, report, train_names, verify_data

CLIP, WARMUP, MEASURED = 1.0, 60, 30  # speed is measured during the warmup, where the rate does not depend on the plan


def pairs(rows, tokenizer):
    """[(request, story)] of the packed documents that have a request."""
    found, document = [], []
    for token in np.asarray(rows).ravel().tolist():
        if not document and token not in (REQUEST, STORY):
            continue  # padding
        document.append(token)
        if token == END:
            if document[0] == REQUEST:
                middle = document.index(STORY)
                found.append((tokenizer.decode(document[1:middle]), tokenizer.decode(document[middle + 1:-1])))
            document = []
    return found


def held_out(story):
    """Two percent of the stories, the same ones in every pass, only measure progress."""
    # A swap changes names, nouns and their "a" or "an", never these words, so a swapped story stays on its side.
    key = " ".join(word for word in re.findall(r"[a-z]+|\d+", story.lower()) if word.isdigit() or word in FUNCTION - {"a", "an"})
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 50 == 0


def prompt(tokenizer, request):
    # shortcut: a request that spells a control token is read as one, escape it before any public use
    text = tokenizer.apply_chat_template([{"role": "user", "content": request}], tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def encode(tokenizer, request, story):
    """(token IDs, where the story starts). The story is encoded alone, as it is when the model writes."""
    before = prompt(tokenizer, request)
    return [*before, *tokenizer.encode(story, add_special_tokens=False), tokenizer.eos_token_id], len(before)


def batches(examples, size, rng):
    """Every example once, in batches of similar length that hold at most `size` tokens with their padding."""
    if max(len(ids) for ids, _ in examples) > size:
        raise ValueError(f"One example is longer than {size} tokens")
    order = list(examples)
    rng.shuffle(order)
    order.sort(key=lambda example: len(example[0]))  # stable, so equal lengths stay shuffled
    found, batch = [], []
    for example in order:
        if (len(batch) + 1) * len(example[0]) > size:
            found.append(batch)
            batch = []
        batch.append(example)
    found.append(batch)
    rng.shuffle(found)
    return found


def collate(batch, pad):
    """(token IDs padded on the right, whether the next token is part of the story)."""
    width = max(len(ids) for ids, _ in batch)
    tokens = torch.full((len(batch), width), pad)
    learned = torch.zeros((len(batch), width), dtype=torch.bool)
    for row, (ids, start) in enumerate(batch):
        tokens[row, :len(ids)] = torch.tensor(ids)
        learned[row, start - 1:len(ids) - 1] = True
    return tokens, learned


def summed_loss(model, tokens, learned):
    """Cross entropy summed over the story tokens, and their number. Padding on the right needs no mask."""
    hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[learned]).float()
    return F.cross_entropy(logits, tokens.roll(-1, 1)[learned], reduction="sum"), learned.sum()


def half(device):
    return torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")


def update(model, optimizer, scaler, parts, rate):
    """One weight update over several collated batches. Return the mean loss, the gradient norm and whether it was skipped."""
    if parts[0][0].device.type != "cuda":
        raise RuntimeError("Cloud CUDA is required for every optimizer step")
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.zero_grad(set_to_none=True)
    targets = sum(int(learned.sum()) for _, learned in parts)
    total = 0.0
    for part in parts:
        with half("cuda"):
            loss, _ = summed_loss(model, *part)
        scaler.scale(loss / targets).backward()
        total += loss.item()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP).item()
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return total / targets, norm, scaler.get_scale() < scale


@torch.no_grad()
def evaluate(model, parts):
    model.eval()
    loss = count = 0
    for tokens, learned in parts:
        with half(tokens.device.type):
            part, targets = summed_loss(model, tokens, learned)
        loss, count = loss + part.item(), count + int(targets)
    model.train()
    return loss / count


def steps_that_fit(planned, done, seconds, wall):
    """The planned number of steps, or fewer when `done` steps in `seconds` show that they would pass the wall time."""
    return max(done + 1, min(planned, int(wall / (seconds / done))))


@torch.inference_mode()
def write(model, tokenizer, request, sampler, seed, max_new_tokens=400):
    """(story, whether it reached its end)."""
    request = fold_accents(plain_text(request)).strip()  # the same plain text as in training
    ids = torch.tensor([prompt(tokenizer, request)], device=model.device)
    torch.manual_seed(seed)
    choice = {"do_sample": True, "temperature": sampler.temperature, "top_p": sampler.top_p, "top_k": 0
              } if sampler.temperature else {"do_sample": False}
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id, **choice)[0, ids.size(1):]
    return tokenizer.decode(out, skip_special_tokens=True), out[-1].item() == tokenizer.eos_token_id


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="folder of the ready-made model")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--passes", type=int, required=True)
    parser.add_argument("--wall-seconds", type=float, required=True)
    parser.add_argument("--batch-tokens", type=int, default=2048)  # 4,096 may not fit a T4 with the 360M model
    parser.add_argument("--batches-per-step", type=int, default=4)
    parser.add_argument("--peak-lr", type=float, default=1e-4)
    parser.add_argument("--final-lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(arguments)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists already")
    if not torch.cuda.is_available():
        raise SystemExit("Training needs a cloud CUDA GPU")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    begun = time.monotonic()
    manifest, _ = verify_data(args.data, json.loads((args.data / "manifest.json").read_text())["vocab_size"])
    own, tokenizer = StoryTokenizer.load(args.data / "tokenizer.json"), AutoTokenizer.from_pretrained(args.model)
    names, parts, checks = train_names(manifest), [], {}
    for number in range(args.passes):
        rows = np.fromfile(args.data / names[number], "<u2").reshape(-1, ROW)
        examples = []
        for request, story in pairs(rows, own):
            if held_out(story):
                checks.setdefault(story, encode(tokenizer, request, story))
            else:
                examples.append(encode(tokenizer, request, story))
        parts += batches(examples, args.batch_tokens, random.Random(f"{args.seed}:{number}"))
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).cuda().train()
    pad = tokenizer.eos_token_id
    on_gpu = lambda batch: tuple(tensor.cuda() for tensor in collate(batch, pad))
    check = [on_gpu(batch) for batch in batches(list(checks.values()), args.batch_tokens, random.Random(0))]
    optimizer = torch.optim.AdamW(parameter_groups(model), lr=args.peak_lr, betas=(.9, .95))
    scaler = torch.amp.GradScaler("cuda")
    planned = len(parts) // args.batches_per_step
    report(event="start", batches=len(parts), planned_steps=planned, held_out=len(checks), before=evaluate(model, check),
           seconds=round(time.monotonic() - begun))
    started, skipped, total = time.monotonic(), 0, planned
    step = 0
    while step < total:
        rate = lr_at(step, total, WARMUP, args.peak_lr, args.final_lr)
        chosen = parts[step * args.batches_per_step:(step + 1) * args.batches_per_step]
        loss, norm, skip = update(model, optimizer, scaler, [on_gpu(batch) for batch in chosen], rate)
        skipped = skipped + 1 if skip else 0
        check_health(skipped, scaler.get_scale())
        step += 1
        seconds = time.monotonic() - started
        if step == MEASURED:
            total = steps_that_fit(planned, step, seconds, args.wall_seconds)
        if step % 20 == 0 or step == total:
            report(event="step", step=step, of=total, loss=round(loss, 4), rate=rate, norm=round(norm, 2), skipped=skip,
                   seconds=round(seconds))
        if step % 300 == 0 and step != total:
            report(event="check", step=step, loss=evaluate(model, check))
    after = evaluate(model, check)
    args.out.mkdir(parents=True)
    model.to(torch.float16).save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    saved = AutoModelForCausalLM.from_pretrained(args.out, dtype=torch.float32).cuda()
    reloaded = evaluate(saved, check)
    report(event="end", steps=total, after=after, reloaded=reloaded, seconds=round(time.monotonic() - started))
    if not abs(reloaded - after) <= .01:  # also when either is NaN
        raise SystemExit("The saved model differs from the trained one")


if __name__ == "__main__":
    main()
