"""One model on one machine: python -m cloud.teacher_worker WORKER_JSON TASKS OUT SECONDS"""

from itertools import batched
import json
import math
import sys
import time

from storygpt.teach import (describe_prompt, fit_prompt, logic_prompt, open_prompt, parse_description, parse_open,
                            parse_story, part_request, write_prompt)

CHUNK = 128  # the clock is checked between chunks


def yes_share(output):
    """How sure the model is of "yes", from 0 to 1, or None when it answers neither yes nor no."""
    odds = {"yes": 0.0, "no": 0.0}
    for item in output.logprobs[0].values():
        word = (item.decoded_token or "").strip().lower()
        if word in odds:
            odds[word] += math.exp(item.logprob)
    return odds["yes"] / sum(odds.values()) if sum(odds.values()) else None


def process(tasks, generate, check):
    """Run one batch. `generate` and `check` take prompts and return texts, and shares of yes."""
    results = [{key: value for key, value in task.items() if key != "example"} for task in tasks]
    opening = [result for result in results if result["kind"] == "open"]
    if opening:
        for result, answer in zip(opening, generate([open_prompt(result["spec"]) for result in opening]), strict=True):
            result |= parse_open(answer, result["spec"]) or {"failed": "open", "answer": answer}
    writing = [(result, task) for result, task in zip(results, tasks) if task["kind"] == "write"]
    for (result, task), answer in zip(writing, generate([write_prompt(task["spec"], task["example"])
                                                         for _, task in writing]), strict=True):
        story, reason = parse_story(answer, task["spec"])
        result |= {"story": story} if story else {"failed": reason, "answer": answer}
    telling = [result for result in results if result["kind"] in ("read", "write") and "failed" not in result]
    for result, answer in zip(telling, generate([describe_prompt(result["story"], result["proof_kind"])
                                                 for result in telling]), strict=True):
        parsed = parse_description(answer, result["story"])
        result |= {"events": parsed[0], "parts": parsed[1], "fits": {}} if parsed else {
            "failed": "description", "answer": answer}
    questions = []  # (where the answer goes, its key, prompt)
    for result in results:
        if "failed" in result:
            continue
        if result["kind"] == "open":
            questions += [(result, "fit", fit_prompt(result["request"], result["story"])),
                          (result, "logic", logic_prompt(result["story"]))]
        elif result["kind"] == "judge":
            questions += [(result, "fit", fit_prompt(result.pop("request"), result["story"])),
                          (result, "logic", logic_prompt(result["story"]))]
        else:
            questions += [(result["fits"], name, fit_prompt(part_request(name, text), result["story"]))
                          for name, text in result["parts"].items()]
    for (target, key, _), share in zip(questions, check([prompt for *_, prompt in questions]), strict=True):
        target[key] = share
    return results


def answer_text(text, thinking):
    """The answer after the model's thinking; empty when it was cut off while still thinking."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return "" if thinking else text


def mixed_up(chat, params, count=32):
    """How many of `count` answers are wrong when all run together. A known TPU bug mixes them up."""
    words = [f"w{number * 7919 % 100003:05}" for number in range(count)]
    prompts = [f"First write the word {word}. Then count from 1 to 60, one number per line, nothing else." for word in words]
    outputs = chat(prompts, params(temperature=0, max_tokens=400))
    return sum(output.text.split() != [word, *map(str, range(1, 61))] for word, output in zip(words, outputs))


def main():
    from vllm import LLM, SamplingParams
    worker, source, target, seconds = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
    deadline = time.monotonic() + seconds
    llm = LLM(model=worker["model"], revision=worker["revision"], tokenizer_revision=worker["revision"], seed=0,
              **worker["options"])
    options = {"chat_template_kwargs": {"enable_thinking": False}, "use_tqdm": False}

    def chat(prompts, settings, thinking=False):
        messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
        kwargs = options | {"chat_template_kwargs": {"enable_thinking": thinking}}
        return [result.outputs[0] for result in llm.chat(messages, settings, **kwargs)] if messages else []

    print("MODEL_READY", worker["name"], round(seconds - (deadline - time.monotonic())), "s", flush=True)
    wrong = mixed_up(chat, SamplingParams)
    print("MIXED_UP", wrong, "of 32", flush=True)
    if wrong > 3:
        raise SystemExit("Answers that run together damage each other")
    thinking = worker.get("thinking", False)
    # Qwen3's advice for thinking mode is temperature .6, top_p .95, top_k 20.
    writing = (SamplingParams(temperature=.6, top_p=.95, top_k=20, max_tokens=3500) if thinking
               else SamplingParams(temperature=.9, top_p=.95, max_tokens=600))
    asking = SamplingParams(temperature=0, max_tokens=1, logprobs=10)
    spent = {"write": 0.0, "check": 0.0}
    tokens = done = 0

    def generate(prompts):
        nonlocal tokens
        begin = time.monotonic()
        outputs = chat(prompts, writing, thinking)
        spent["write"] += time.monotonic() - begin
        tokens += sum(len(output.token_ids) for output in outputs)
        return [answer_text(output.text, thinking) for output in outputs]

    def check(prompts):
        begin = time.monotonic()
        shares = [yes_share(output) for output in chat(prompts, asking)]
        spent["check"] += time.monotonic() - begin
        return shares

    with open(source) as lines, open(target, "a") as out:
        for batch in batched(map(json.loads, lines), CHUNK):
            if time.monotonic() > deadline:
                print("STOPPED_ON_TIME", worker["name"], flush=True)
                break
            results = process(batch, generate, check)
            out.writelines(json.dumps(result) + "\n" for result in results)
            out.flush()
            done += len(results)
            print("PROGRESS", worker["name"], json.dumps({
                "done": done, "failed": sum("failed" in result for result in results), "of": len(results),
                "written_tokens": tokens, "tokens_per_second": round(tokens / max(spent["write"], 1e-9)),
                **{f"{key}_seconds": round(value) for key, value in spent.items()}}), flush=True)


if __name__ == "__main__":
    main()
