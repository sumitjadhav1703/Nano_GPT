---
name: NanoGPT
description: A picture-book cover that is also a working language-model demo.
colors:
  cobalt: "#1d3fbf"
  cobalt-night: "#1a3399"
  sea: "#5f7ff0"
  sea-night: "#4a68d6"
  marigold: "#ffc233"
  marigold-hover: "#ffd166"
  mark: "#8a5a00"
  guess: "#ffcf57"
  guess-night: "#846210"
  ground: "#ffffff"
  ground-night: "#0d1430"
  panel: "#edf2ff"
  panel-night: "#17214a"
  ink: "#14204a"
  ink-night: "#eef2ff"
  muted: "#4a5680"
  muted-night: "#aebae3"
  accent-night: "#9db2ff"
typography:
  display:
    fontFamily: "Bricolage Grotesque, sans-serif"
    fontSize: "clamp(3rem, 9vw, 4.5rem)"
    fontWeight: 800
    lineHeight: 1
    letterSpacing: "-0.035em"
  heading:
    fontFamily: "Bricolage Grotesque, sans-serif"
    fontSize: "1.5rem"
    fontWeight: 800
  story:
    fontFamily: "Source Serif, Georgia, serif"
    fontSize: "1.3rem"
    lineHeight: 1.7
  body:
    fontFamily: "Source Sans, sans-serif"
    fontSize: "1rem"
    lineHeight: 1.6
rounded:
  control: "0.75rem"
  panel: "1rem"
  button: "9999px"
components:
  button-primary:
    backgroundColor: "{colors.marigold}"
    textColor: "{colors.ink}"
    rounded: "{rounded.button}"
    height: "2.75rem"
  button-primary-hover:
    backgroundColor: "{colors.marigold-hover}"
  story-panel:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.ink}"
    rounded: "{rounded.panel}"
---

# NanoGPT design

## Overview

A flat, cut-paper picture book: a cobalt sea, a paper boat and marigold. The visitor's words and the model's words form one passage, and the model's doubt is visible inside it. The code is in `nanogpt/app.py` (`PAGE_STYLE`) and `.streamlit/config.toml`.

## Colors

Cobalt fills the header band, slider, links and probability bars. Marigold belongs to the main button, the boat's bow and the marks on uncertain text. Everything else is white with pale blue panels, or navy at night. Names ending in `-night` are the dark-theme values.

Custom colours use CSS `light-dark()`, which follows the `color-scheme` that Streamlit sets. Streamlit's own widgets read `[theme.light]` and `[theme.dark]`. Change both places together.

## Typography

Bricolage Grotesque is for the title and section headings only. It loads from Google Fonts and falls back to a sans-serif. Story text and the opening editor use Streamlit's bundled Source Serif. Labels, buttons and data use its bundled Source Sans.

## Layout

The content is at most 76rem wide. Two rows share one 5:6 column grid: editor and story, then predictions and explanation. The story panel stretches to the bottom of the button. At 760px and below, everything stacks in reading order.

## Elevation & Depth

No shadows. Depth comes from overlapping flat shapes and the tinted panel.

## Shapes

Pills for buttons and example openings, soft corners for the editor and panel, and one repeating wave at the foot of the band.

## Components

- **Confidence marks:** no mark at 80% or more, a dotted underline from 40 to 80%, and a marigold fill with a solid underline below 40%. The underline style carries the meaning without colour. A hidden sentence gives screen readers the count.
- **Prediction bars:** a real table. Bar width is the probability on a scale of 0 to 100%.
- **Focus:** a 3px outline, white on the cobalt header and the accent colour elsewhere.

## Do's and Don'ts

- Do keep text contrast at 4.5:1 or more in both themes.
- Do check both themes and a 375px screen after a Streamlit upgrade, because the CSS targets its test IDs.
- Don't use inline SVG in `st.html`; Streamlit removes it. Use a CSS background.
- Don't add a second accent colour, shadows, gradients or decorative motion.
