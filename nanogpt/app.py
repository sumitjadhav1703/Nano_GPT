"""Serve the GPT weights with CPU inference only."""

import codecs
import logging
import os
from html import escape
from itertools import groupby
from pathlib import Path
from stat import S_ISREG

import streamlit as st
import torch

from model import EXPECTED, build_model, decode, encode
from train import CONFIG

LOGGER = logging.getLogger(__name__)
EXAMPLE_OPENINGS = {
    "A fox in the woods": "Once upon a time, a fox found",
    "The paper boat": "Mina found a blue paper boat floating in a puddle.",
    "The library bell": "The library bell rang, but no one was at the door.",
}
PAGE_STYLE = """
<style>
.stApp {
    --band: light-dark(#1d3fbf, #1a3399);
    --sea: light-dark(#5f7ff0, #4a68d6);
    --ground: light-dark(#ffffff, #0d1430);
    --panel: light-dark(#edf2ff, #17214a);
    --ink: light-dark(#14204a, #eef2ff);
    --muted: light-dark(#4a5680, #aebae3);
    --accent: light-dark(#1d3fbf, #9db2ff);
    --guess: light-dark(#ffcf57, #846210);
    --mark: light-dark(#8a5a00, #ffc233);
    --track: light-dark(#d5dffc, #2b3869);
    --boat: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 300 170'%3E%3Cpath fill='%23fff' d='M150 6 213 108V120L150 140 87 120V108Z'/%3E%3Cpath fill='%23d5dffc' d='M150 6 213 108V120L150 140Z'/%3E%3Cpath fill='%23c3d1ff' d='M10 84 150 128 100 166H72Z'/%3E%3Cpath fill='%23ffc233' d='M290 84 150 128 200 166H228Z'/%3E%3Cpath fill='%23a5b8f5' d='M150 128 200 166H100Z'/%3E%3C/svg%3E");
    --wave: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 120 24'%3E%3Cpath d='M0 12C20 0 40 0 60 12S100 24 120 12V24H0Z'/%3E%3C/svg%3E");
}
.stApp ::selection { background: #ffc233; color: #14204a; }
.stApp [data-testid="stBaseButton-primary"]:enabled { border-color: var(--mark); background: #ffc233; color: #14204a; }
.stApp [data-testid="stBaseButton-primary"] p { font-size: 1.0625rem; font-weight: 600; }
.stApp [data-testid="stBaseButton-primary"]:enabled:hover { background: #ffd166; }
.stApp textarea { caret-color: var(--accent); font-family: "Source Serif", Georgia, serif; font-size: 1.125rem; line-height: 1.6; }
.stApp [data-testid="stCaptionContainer"] { color: var(--muted); opacity: 1; }
.stApp [data-testid="stCaptionContainer"] p { text-wrap: balance; }
.stApp [data-testid="stSliderTickBar"] * { color: var(--muted); }
/* This counter shows characters; the caption below shows the byte limit that applies. */
.stApp [data-testid="stTextArea"] [data-testid="InputInstructions"] { display: none; }
.stApp [data-testid="stCheckbox"] label:has(input:checked) > div:first-child > div { background: var(--ground); }
.st-key-story_workbench [data-testid^="stBaseButton-"] { min-height: 2.75rem; }
.st-key-example_opening [role="radiogroup"], .st-key-example_opening [data-testid="stButtonGroup"] > div { gap: 0.5rem; }
[data-testid="stHeader"] { background: var(--band); }
[data-testid="stHeader"] :is(button, a, span, svg) { color: #ffffff; }
[data-testid="stMain"] { container-type: inline-size; }
[data-testid="stMainBlockContainer"] {
    max-width: 76rem;
    padding: 3.75rem clamp(1.25rem, 4vw, 3rem) 5rem;
}
.st-key-story_workbench :is(button, textarea, input, summary, a, [role="slider"]):focus-visible {
    outline: 3px solid var(--accent);
    outline-offset: 3px;
}
/* These three draw focus on a hidden, clipped or same-coloured element by default. */
[data-testid="stHeader"] button:focus-visible { outline: 3px solid #ffffff; outline-offset: 2px; box-shadow: none; }
.stApp [data-testid="stCheckbox"] label:has(input:focus-visible) { outline: 3px solid var(--accent); outline-offset: 3px; }
[data-testid="stTextArea"] [data-baseweb="textarea"]:has(textarea:focus-visible) { outline: 3px solid var(--accent); outline-offset: -3px; }
.stApp .st-key-story_workbench textarea:focus-visible { outline: none; }

.band {
    position: relative;
    isolation: isolate;
    padding: 0 0 4.75rem;
    color: #ffffff;
}
.band h1 {
    margin: 0;
    padding: 0;
    color: inherit;
    font-family: "Bricolage Grotesque", sans-serif;
    font-weight: 800;
    font-size: clamp(3rem, 9vw, 4.5rem);
    letter-spacing: -0.035em;
    line-height: 1;
}
.band p { margin: 0.75rem 0 0; max-width: 34rem; font-size: 1.25rem; line-height: 1.45; text-wrap: pretty; }
.band .facts { min-height: 1.5rem; margin-top: 0.75rem; color: #d5dffc; font-size: 1rem; text-wrap: balance; }
.band :is(.sky, .sea, .shore) { position: absolute; inset-inline: calc(50% - 50cqw); bottom: 2px; }
.band .sky { top: 0; z-index: -1; background: var(--band); }
.band .sea {
    height: 3.75rem;
    background: var(--sea);
    mask: var(--wave) repeat-x 2.5rem 0 / 7.5rem 1.5rem, linear-gradient(#000 0 0) no-repeat 0 1.45rem;
}
.band .shore { bottom: 0; height: 1.5rem; background: var(--ground); mask: var(--wave) repeat-x 0 0 / 7.5rem 1.5rem; }
.band .boat {
    position: absolute;
    right: 2%;
    bottom: 2rem;
    width: clamp(9rem, 26vw, 19rem);
    aspect-ratio: 300 / 170;
    background: var(--boat) no-repeat center / contain;
}

.story { color: var(--ink); font-family: "Source Serif", Georgia, serif; font-size: 1.3rem; line-height: 1.7; }
.story p { margin: 0; max-width: 34em; font: inherit; overflow-wrap: anywhere; white-space: pre-line; }
.story .opening { font-weight: 700; }
.story .unsure, .key .unsure { border-bottom: 2px dotted var(--mark); }
.story .guess, .key .guess { background: var(--guess); border-bottom: 2px solid var(--mark); }
.story span { box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.empty { color: var(--muted); font-size: 1.125rem; line-height: 1.6; max-width: 30rem; }
.key { display: grid; grid-template-columns: repeat(2, max-content); gap: 0.5rem 1.25rem; margin: 0; color: var(--ink); font-size: 0.95rem; }
.key b { font-weight: 600; }
.key .guess { padding: 0 0.3rem; }
.unseen { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
.st-key-story_panel { padding: clamp(1.25rem, 3vw, 2rem); border-radius: 1rem; background: var(--panel); }

.bars { width: 100%; border-collapse: collapse; color: var(--ink); font-size: 1rem; font-variant-numeric: tabular-nums; }
.bars :is(th, td) { padding: 0.45rem 0; border: 0; font-weight: 400; text-align: left; }
.bars thead th { color: var(--muted); font-size: 0.95rem; }
.bars tbody th { width: 34%; padding-right: 1rem; }
.bars code { margin-left: 0.2rem; background: none; color: var(--muted); font-size: 0.875rem; }
.bars :is(th, td):last-child { width: 4.5rem; text-align: right; }
.bar { height: 0.875rem; border-radius: 0.25rem; background: var(--track); overflow: hidden; }
.bar i { display: block; height: 100%; min-width: 2px; background: var(--accent); }

.st-key-details { margin-top: 1.5rem; }
.st-key-how_it_works p { max-width: 68ch; line-height: 1.6; }
@media (max-width: 760px) {
    .st-key-story_workbench [data-testid="stHorizontalBlock"] { flex-direction: column; gap: 2rem; }
    .st-key-story_workbench [data-testid="stColumn"] { flex: 1 1 auto; width: 100%; min-width: 0; }
    .band { padding-bottom: 9.5rem; }
}
@media (prefers-reduced-motion: reduce) {
    .stApp * { transition-duration: 0.01ms !important; }
}
</style>
"""


@st.cache_resource
def load_checkpoint(path, modified_ns):
    # Streamlit includes the file modification time in the cache key.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("mode") not in {"gpt", "sft"}:
        raise ValueError("Expected a NanoGPT base or supervised inference checkpoint")
    if (checkpoint.get("source_sha256") != EXPECTED["gpt.py"][0]
            or checkpoint.get("config") != CONFIG):
        raise ValueError("Checkpoint provenance or model configuration does not match NanoGPT")
    model = build_model(CONFIG, torch.device("cpu"))
    model.load_state_dict(checkpoint["weights"], strict=True)
    if not all(torch.isfinite(tensor).all().item() for tensor in model.state_dict().values()):
        raise ValueError("Checkpoint contains non-finite model state")
    return model.eval(), checkpoint["mode"], CONFIG["block_size"], checkpoint.get("step")


def choose_example():
    selected = st.session_state.example_opening
    if selected is not None:
        st.session_state.story_opening = EXAMPLE_OPENINGS[selected]
        st.session_state.example_opening = None


def model_prompt(opening, mode):
    return f"Continue: {opening}\nStory:" if mode == "sft" else opening


def byte_meaning(value):
    names = {9: "Tab", 10: "Line feed", 13: "Carriage return", 32: "Space"}
    if value in names:
        return names[value]
    if 33 <= value <= 126:
        return f"“{chr(value)}”"
    if value < 32 or value == 127:
        return "Control byte"
    if value < 192:
        return "UTF-8 continuation byte"
    if 194 <= value <= 244:
        return "UTF-8 lead byte"
    return "Invalid UTF-8 byte"


def readable_pieces(output, chances):
    """Pair each decoded character with the lowest probability among its bytes."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pieces, lowest = [], 1.0
    for position, (value, chance) in enumerate(zip(output, chances), start=1):
        lowest = min(lowest, chance)
        text = decoder.decode(bytes([value]), final=position == len(output))
        if text:
            pieces.append((text, lowest))
            lowest = 1.0
    return pieces


def confidence(piece):
    chance = piece[1]
    return "" if chance >= 0.8 else "unsure" if chance >= 0.4 else "guess"


def marked_text(pieces):
    html = []
    for band, group in groupby(pieces, key=confidence):
        text = escape("".join(piece for piece, _ in group))
        html.append(f'<span class="{band}">{text}</span>' if band else text)
    return "".join(html)


def continue_story(model, opening, mode, context_length, budget):
    encoded = encode(model_prompt(opening, mode))
    x = torch.tensor([encoded[-context_length:]], dtype=torch.long)
    output, chances = [], []
    with torch.inference_mode():
        # Same sampling as the lecture's generate(), which does not return probabilities.
        for _ in range(budget):
            logits, _ = model(x[:, -context_length:])
            probs = logits[:, -1].softmax(dim=-1)
            if not output:
                likely, choices = probs[0].topk(5)
            token = torch.multinomial(probs, num_samples=1)
            output.append(token.item())
            chances.append(probs[0, token].item())
            x = torch.cat((x, token), dim=1)
    return {
        "opening": opening,
        "continuation": decode(output),
        "pieces": readable_pieces(output, chances),
        "budget": budget,
        "uses_tail": len(encoded) > context_length,
        "predictions": [
            {"Byte": f"0x{token:02x}", "Meaning": byte_meaning(token), "Probability": f"{chance:.1%}"}
            for token, chance in zip(choices.tolist(), likely.tolist())
        ],
    }


def show_band(place, facts=""):
    place.html(
        '<div class="band"><div class="sky"></div><h1>NanoGPT</h1>'
        "<p>Start a story. A tiny GPT, trained from random weights, carries it on one byte at a time.</p>"
        f'<p class="facts">{facts}</p>'
        '<div class="boat"></div><div class="sea"></div><div class="shore"></div></div>'
    )


def show_result(result, draft, budget, context_length):
    if result is None:
        st.html(
            '<p class="empty">Press “Continue story” and the model’s words will appear here, right after '
            "yours. Marked letters show where it was guessing.</p>"
        )
        return
    if (result["opening"], result["budget"]) != (draft, budget):
        st.caption("Previous result. Continue your current draft to update it.")
    if result["uses_tail"]:
        st.caption(f"This result used the final {context_length} bytes of the submitted opening.")
    show_confidence = st.session_state.get("show_confidence", True)
    text = marked_text(result["pieces"]) if show_confidence else escape(result["continuation"])
    st.html(
        '<div class="story"><p><span class="unseen">Your opening: </span>'
        f'<span class="opening">{escape(result["opening"])}</span>'
        f'<span class="unseen"> NanoGPT’s continuation: </span>{text}</p></div>'
    )
    st.toggle("Show confidence", value=True, key="show_confidence")
    if show_confidence:
        guesses = sum(confidence(piece) == "guess" for piece in result["pieces"])
        st.html(
            f'<p class="unseen">{guesses} of {len(result["pieces"])} characters were under 40% sure.</p>'
            '<p class="key"><span><b>Bold</b> your words</span>'
            "<span><b>Plain</b> 80% sure or more</span>"
            '<span><b class="unsure">Dotted</b> 40 to 80%</span>'
            '<span><b class="guess">Solid</b> under 40%</span></p>'
        )


def show_predictions(predictions):
    st.header("What it expected next", anchor=False)
    st.caption("The five most likely bytes right after your opening, before it picked one.")
    rows = "".join(
        f'<tr><th scope="row">{escape(row["Meaning"])} <code>{row["Byte"]}</code></th>'
        f'<td aria-hidden="true"><div class="bar"><i style="width:{row["Probability"]}"></i></div></td>'
        f'<td>{row["Probability"]}</td></tr>'
        for row in predictions
    )
    st.html(
        '<table class="bars"><thead><tr><th scope="col">Next byte</th><td aria-hidden="true"></td>'
        f'<th scope="col">Chance</th></tr></thead><tbody>{rows}</tbody></table>'
    )


def main():
    st.set_page_config(page_title="NanoGPT", layout="wide")
    st.html(PAGE_STYLE)
    with st.container(key="story_workbench"):
        band = st.empty()
        show_band(band)
        path = Path(os.environ.get("TINYVERSE_CHECKPOINT", "weights/best.pt"))
        try:
            file_info = path.stat()
            if not S_ISREG(file_info.st_mode):
                raise FileNotFoundError(path)
            model, mode, context_length, step = load_checkpoint(path, file_info.st_mtime_ns)
        except FileNotFoundError:
            st.info("The trained model weights have yet to be published.")
            return
        except Exception:
            LOGGER.exception("Unable to load the NanoGPT inference checkpoint")
            st.error("NanoGPT could not load its model. Try again later.")
            return

        parameters = sum(weight.numel() for weight in model.parameters())
        show_band(band, f"{parameters:,} parameters · {context_length} bytes of context · runs on a CPU")
        input_limit = context_length - len(encode(model_prompt("", mode)))
        st.session_state.setdefault("story_opening", EXAMPLE_OPENINGS["A fox in the woods"])
        st.pills("Pick an opening, or write your own", list(EXAMPLE_OPENINGS),
                 key="example_opening", on_change=choose_example)
        editor, result_column = st.columns([5, 6], gap="large")
        with editor:
            st.header("Your opening", anchor=False)
            opening = st.text_area("Story opening", key="story_opening", max_chars=context_length,
                                   height=96, label_visibility="collapsed")
            byte_count = len(encode(opening))
            st.caption(f"{byte_count} / {input_limit} UTF-8 bytes")
            over_limit = byte_count > input_limit
            if over_limit and mode == "sft":
                st.warning(f"Remove {byte_count - input_limit} bytes to leave room for the instruction.")
            elif over_limit:
                st.info(f"The model uses the final {context_length} bytes.")
            budget = st.slider("Bytes to write (about one per letter)", 16, 128, 80, key="output_budget")
            submitted = st.button("Continue story", type="primary", width="stretch",
                                  disabled=over_limit and mode == "sft")
            if submitted and not opening.strip():
                st.warning("Enter a story opening.")

        with result_column:
            st.header("The story", anchor=False)
            with st.container(key="story_panel", height="stretch"):
                if submitted and opening.strip() and not (over_limit and mode == "sft"):
                    pending = st.empty()
                    pending.info("Writing the continuation…")
                    try:
                        st.session_state.story_result = continue_story(
                            model, opening, mode, context_length, budget,
                        )
                    except Exception:
                        LOGGER.exception("Unable to generate a NanoGPT continuation")
                        pending.error("NanoGPT could not finish this continuation. Try again.")
                    else:
                        pending.empty()
                result = st.session_state.get("story_result")
                show_result(result, opening, budget, context_length)

        if result:
            with st.container(key="details"):
                predictions, explanation = st.columns([5, 6], gap="large")
            with predictions:
                show_predictions(result["predictions"])
        else:
            explanation = st.container()
        with explanation, st.container(key="how_it_works"):
            st.header("How it works", anchor=False)
            st.markdown(
                "NanoGPT reads text as bytes: one small number for each English letter, space or mark. "
                "It gives every possible next byte a chance, picks one using those chances, adds it to "
                "the text and starts again. It never plans ahead, so a story can wander."
            )
            st.markdown(
                "NanoGPT was trained from random weights on "
                "[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). "
                "The decoder comes from "
                "[Andrej Karpathy’s GPT lecture](https://github.com/karpathy/ng-video-lecture). "
                "Continuations can repeat, contain malformed words, or show replacement characters."
            )
            checkpoint = {"gpt": "Base GPT", "sft": "Supervised GPT"}[mode]
            if isinstance(step, int):
                checkpoint += f" at {step:,} training steps"
            st.caption(checkpoint)


if __name__ == "__main__":
    main()
