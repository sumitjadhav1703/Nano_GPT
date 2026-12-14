"""Serve the GPT weights with CPU inference only."""

import logging
import os
from pathlib import Path
from stat import S_ISREG

import streamlit as st
import torch

from model import EXPECTED, build_model, decode, encode
from train import CONFIG

LOGGER = logging.getLogger(__name__)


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
    return model.eval(), checkpoint["mode"], CONFIG["block_size"]


st.title("NanoGPT")
st.caption("An educational byte-level GPT trained from random weights to continue short English stories.")
st.caption(
    "Decoder from [Andrej Karpathy’s GPT lecture](https://github.com/karpathy/ng-video-lecture). "
    "Trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). "
    "Continuations can repeat, contain malformed words, or show replacement characters."
)
path = Path(os.environ.get("TINYVERSE_CHECKPOINT", "weights/best.pt"))
try:
    file_info = path.stat()
    if not S_ISREG(file_info.st_mode):
        raise FileNotFoundError(path)
    model, mode, context_length = load_checkpoint(path, file_info.st_mtime_ns)
except FileNotFoundError:
    st.info("The trained model weights have yet to be published.")
    st.stop()
except Exception:
    LOGGER.exception("Unable to load the NanoGPT inference checkpoint")
    st.error("NanoGPT could not load its model. Try again later.")
    st.stop()
prompt = st.text_area("Story opening", "Once upon a time, a fox found", max_chars=256)
length = st.slider("Maximum new bytes", 16, 128, 80)

if st.button("Continue story", type="primary"):
    if not prompt.strip():
        st.warning("Enter a story opening.")
        st.stop()
    prefix = f"Continue: {prompt}\nStory:" if mode == "sft" else prompt
    ids = encode(prefix)
    if len(ids) > context_length:
        st.info(f"The model only sees the most recent {context_length} bytes.")
        if mode == "sft":
            st.warning("Shorten the opening to preserve its instruction.")
            st.stop()
    x = torch.tensor([ids[-context_length:]], dtype=torch.long)
    with torch.inference_mode():
        logits, _ = model(x)
        probs, choices = logits[0, -1].softmax(dim=-1).topk(5)
        output = model.generate(x, length)[0, x.size(1):].tolist()
    st.text(decode(output))
    with st.expander("Next-byte predictions for your opening"):
        st.table([{"Byte": f"0x{token:02x}", "Probability": f"{chance:.1%}"}
                  for token, chance in zip(choices.tolist(), probs.tolist())])
