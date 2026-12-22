# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Three groups, treated equally:

- Recruiters and portfolio visitors, who need to see within seconds what was built and try it once.
- People learning how language models work, who want to see byte-by-byte prediction.
- Casual visitors, who want to start a story and read what comes back.

## Product Purpose

The public demo continues a story opening with a small GPT and shows how it predicted each byte. It succeeds when a visitor tries it, reads the result and understands that the model guesses one byte at a time.

## Positioning

The model was trained from random weights for this project, and the page shows its real probabilities for the visitor's own text.

## Operating Context

A Streamlit app, `nanogpt/app.py`, on Streamlit Community Cloud with CPU inference. The host pulls from `main`. Visitors arrive by link on phones and laptops, and the free app may be asleep when they do.

## Capabilities and Constraints

- Continues an opening by 16 to 128 bytes. The context is 256 bytes.
- It continues text. It does not follow requests; that is the version 2 research goal.
- Output can repeat, contain malformed words or show replacement characters. The page says so.
- The platform stays Streamlit. The model, weights and sampling are not part of design work.

## Brand Commitments

The name is NanoGPT. Credit Andrej Karpathy for the decoder and TinyStories for the data.

## Evidence on Hand

The model's own output and probabilities, and its parameter count. There are no testimonials, user counts or quality claims, so do not add any.

## Product Principles

1. Show the model working before explaining it.
2. Use real numbers from the visitor's own run.
3. State the model's limits plainly.
4. Keep the story readable for someone who ignores the technical parts.

## Accessibility & Inclusion

Text contrast of at least 4.5:1, full keyboard use, no meaning carried by colour alone, and reduced motion respected.
