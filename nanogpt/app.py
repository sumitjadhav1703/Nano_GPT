"""Serve the GPT weights with CPU inference only."""

import logging
import os
from html import escape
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
WORKBENCH_STYLE = """
<style>
.st-key-story_workbench {
    max-width: 72rem;
    margin-inline: auto;
}
.st-key-story_workbench :is(button, textarea, input, summary, [role="combobox"], [role="slider"]):focus-visible {
    outline: 2px solid var(--primary-color, #286047);
    outline-offset: 3px;
}
.story-reading {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.18rem;
    line-height: 1.65;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
}
.story-reading p {
    margin: 0;
    font: inherit;
}
.story-empty {
    display: flex;
    min-height: 10rem;
    align-items: center;
    padding: 1.25rem;
    border-radius: 0.6rem;
    background: var(--secondary-background-color, #f0ece1);
}
.st-key-story_workbench table {
    font-variant-numeric: tabular-nums;
}
@media (max-width: 760px) {
    .st-key-story_workbench [data-testid="stHorizontalBlock"] {
        flex-direction: column;
        gap: 1.5rem;
    }
    .st-key-story_workbench [data-testid="stColumn"] {
        flex: 1 1 auto;
        width: 100%;
        min-width: 0;
    }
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


def continue_story(model, opening, mode, context_length, budget):
    encoded = encode(model_prompt(opening, mode))
    x = torch.tensor([encoded[-context_length:]], dtype=torch.long)
    with torch.inference_mode():
        logits, _ = model(x)
        probs, choices = logits[0, -1].softmax(dim=-1).topk(5)
        output = model.generate(x, budget)[0, x.size(1):].tolist()
    return {
        "opening": opening,
        "continuation": decode(output),
        "budget": budget,
        "uses_tail": len(encoded) > context_length,
        "predictions": [
            {"Byte": f"0x{token:02x}", "Meaning": byte_meaning(token), "Probability": f"{chance:.1%}"}
            for token, chance in zip(choices.tolist(), probs.tolist())
        ],
    }


def show_result(result, draft, budget, context_length):
    if result is None:
        st.html('<div class="story-empty">Continue your opening to see what NanoGPT writes.</div>')
        return
    if (result["opening"], result["budget"]) != (draft, budget):
        st.caption("Previous result. Continue your current draft to update it.")
    if result["uses_tail"]:
        st.caption(f"This result used the final {context_length} bytes of the submitted opening.")
    st.caption("Submitted opening")
    st.html(f'<div class="story-reading"><p>{escape(result["opening"])}</p></div>')
    st.caption(f"Generated continuation · {result['budget']} bytes")
    st.html(f'<div class="story-reading"><p>{escape(result["continuation"])}</p></div>')
    with st.expander("Next-byte predictions for your opening"):
        st.caption("Five most likely bytes before any continuation is sampled.")
        st.table(result["predictions"])


def main():
    st.set_page_config(page_title="NanoGPT", layout="wide")
    st.html(WORKBENCH_STYLE)
    with st.container(key="story_workbench"):
        st.title("NanoGPT")
        st.markdown("Write a story opening and see what a small byte-level model predicts next.")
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

        input_limit = context_length - len(encode(model_prompt("", mode)))
        st.session_state.setdefault("story_opening", EXAMPLE_OPENINGS["A fox in the woods"])
        editor, result_column = st.columns([5, 6], gap="large")
        with editor:
            st.subheader("Opening")
            opening = st.text_area("Story opening", key="story_opening", max_chars=context_length,
                                   height=156, label_visibility="collapsed")
            byte_count = len(encode(opening))
            st.caption(f"{byte_count} / {input_limit} UTF-8 bytes")
            over_limit = byte_count > input_limit
            if over_limit and mode == "sft":
                st.warning(f"Remove {byte_count - input_limit} bytes to leave room for the instruction.")
            elif over_limit:
                st.info(f"The model uses the final {context_length} bytes.")
            st.selectbox("Example openings", list(EXAMPLE_OPENINGS), index=None,
                         key="example_opening", on_change=choose_example)
            budget = st.slider("Maximum new bytes", 16, 128, 80, key="output_budget")
            submitted = st.button("Continue story", type="primary", disabled=over_limit and mode == "sft")
            if submitted and not opening.strip():
                st.warning("Enter a story opening.")

        with result_column:
            st.subheader("Continuation")
            if submitted and opening.strip() and not (over_limit and mode == "sft"):
                pending = st.empty()
                pending.info("Generating a continuation…")
                try:
                    st.session_state.story_result = continue_story(
                        model, opening, mode, context_length, budget,
                    )
                except Exception:
                    LOGGER.exception("Unable to generate a NanoGPT continuation")
                    pending.error("NanoGPT could not finish this continuation. Try again.")
                else:
                    pending.empty()
            show_result(st.session_state.get("story_result"), opening, budget, context_length)

        with st.expander("About the model"):
            checkpoint = {"gpt": "Base GPT", "sft": "Supervised GPT"}[mode]
            if isinstance(step, int):
                checkpoint += f" at {step:,} training steps"
            st.caption(f"{checkpoint} · {context_length}-byte context · CPU inference")
            st.markdown(
                "NanoGPT was trained from random weights on "
                "[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). "
                "The decoder comes from "
                "[Andrej Karpathy’s GPT lecture](https://github.com/karpathy/ng-video-lecture). "
                "Continuations can repeat, contain malformed words, or show replacement characters."
            )


if __name__ == "__main__":
    main()
