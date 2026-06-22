# Project: ML Kerning

A short, plain-language summary of the project. Written so a type designer can read it and, if they want, rebuild the same idea on their own data — type terms that have an ML-specific meaning here are explained, and ML terms are explained on first use.

## Goal

Take an unkerned OTF, predict sensible kerning for every relevant pair automatically, and write the result back as a normal kerned OTF. Kerning is expressed in **em-fractions** (see below) so the model is **UPM-independent** (see below), and the predictions go back into the font as a fresh `kern` feature in GPOS.

End state: a single Python script you point at `input.otf` and get `output.otf`. That script exists and works (see stage 3 below), but the quality isn't designer-grade yet.

## A few terms used in a specific way

Type-side:

- **em-fraction** — instead of expressing kerning in font units (e.g. −40 units in a 1000-UPM font), we express it as a fraction of the em (−0.040 em). All inputs and outputs of the model use this form. Side bearings are also fed in as em-fractions for the same reason.
- **UPM-independent** — because we never use raw font units anywhere in training, the model doesn't care whether a font is built on a 1000-UPM grid, a 2048-UPM grid, or anything else. The same model handles all of them, and the predicted kerns convert cleanly back to whatever UPM the target font uses.

ML-side:

- **Model / neural network** — a big stack of multiplications with adjustable numbers ("weights") inside. The weights start random; training nudges them until the model's output matches the examples we show it.
- **Training** — we show the model many (input, correct answer) pairs. Each time it guesses, we measure how wrong it was, and adjust the weights a tiny bit. After enough rounds it generalises and gives reasonable answers on inputs it never saw.
- **Loss** — the number that measures "how wrong was this guess." Training tries to make it smaller.
- **Checkpoint** — a saved snapshot of all the weights at some point in training. We keep the best one and re-use it at inference time.
- **Held-out / validation fonts** — a chunk of the dataset we hide from the model during training, so we can later test it on fonts it has truly never seen.
- **GPU** — the hardware that runs all this. Training is impractical on CPU; any modern NVIDIA GPU with several GB of memory works for the predictor, and a beefy one (e.g. an A100) brings full training down to a few hours.

## What you need to reproduce this

- **A folder of OTFs** that contain hand-kerned pairs in their GPOS. The more varied the better — different weights, widths, x-heights, contrast, both serif and sans. A few hundred fonts is enough to get something working; more is better.
- **A GPU** with enough memory to fit a small CNN and a small attention model. The example run in this repo used a single NVIDIA A100 (80 GB), but the models are small enough that a consumer GPU (8 GB+) can train them too, just more slowly.
- **The standard Python stack** for this kind of work: PyTorch, fontTools, freetype-py, SciPy, NumPy. `environment.yml` pins the exact versions used here.

## The data

From the source OTFs we build two things, plus a couple of indexes:

- **Letter pairs** to train on, drawn from each font's GPOS kern feature. Two kinds of pair are needed:
  - **Real kerns** — every explicit pair the designer set, with the kern value converted to em-fractions.
  - **Zero-kerned pairs** — pairs the designer *didn't* kern. Without these the model would learn to kern *everything*, including pairs that should stay neutral. We sample these at roughly a 5:1 ratio versus the real kerns.
- **Per-glyph renderings** — every glyph from every font is rendered to a small image (128×128 in the example run), ink-cropped, and stored as a NumPy array.
- **Per-glyph metrics** — advance width, LSB, RSB, plus the font's UPM, stored as a small JSON per font. These let us convert between em-fractions and font units later.

In the example run on 279 trial OTFs this produced about **2.1 million pairs** (~818 000 real, ~1.3 million zero) across 273 fonts (6 contributed no usable kerning).

Built by `scripts/extract_data.py`. One gotcha worth noting for type folks: many fonts wrap their PairPos lookups inside Extension lookups (GPOS LookupType 9), so the extractor has to unwrap them; both Format 1 (explicit pairs) and Format 2 (class-based) are handled, with Format 2 expanded out to explicit pairs in memory.

## Why SDFs instead of black-and-white pictures

We don't feed the model a plain bitmap of each glyph. We feed it a **signed distance field (SDF)**: at every pixel, the value is the distance to the nearest outline — negative inside the ink, positive outside, normalised so values sit roughly in [−1, 1].

Why: the model needs to reason about "how far apart are these two shapes" and "where does this curve start to lean in." A plain bitmap only says "ink / no ink" at each pixel. An SDF carries the proximity information directly, which makes the model's job much easier and the learned weights better behaved.

## The pipeline

Three stages. Stages 1 and 2 are trained once and re-used; stage 3 is what you run on a new font.

### Stage 1 — A network that "understands" glyph shapes

We train a small network called an **autoencoder**. The idea: give it a glyph image, force it to squeeze the image down to a small summary, then ask it to rebuild the original image *from that summary alone*. To succeed it must internalise what actually matters about a glyph — stems, terminals, curve direction, where ink is heavy.

We don't care about the rebuilt picture itself. We care about the squeezed summary in the middle. That summary becomes the input for stage 2.

Important detail: instead of a single summary vector, we keep a small *grid* of features (think e.g. an 8×8 grid where each cell describes one region of the glyph). This lets stage 2 attend to *where* on each glyph things happen — the top-right of an A vs. the bottom-left of a V — instead of just an overall description.

- Script: `scripts/train_ae.py`
- Reference timing: in the example run, ~5 minutes for 50 epochs on an A100 (one epoch = one full pass through all glyphs). On a consumer GPU expect tens of minutes to an hour.
- Output: a checkpoint, plus a record of which fonts are training vs. held-out so stage 2 uses the same split.

### Stage 2 — The kerning predictor

A second network that takes one letter pair at a time and outputs a single number: the kerning, as an em-fraction. Its inputs are:

1. The grid-of-features for the **left** glyph (from stage 1).
2. The grid-of-features for the **right** glyph.
3. The RSB of the left glyph and the LSB of the right glyph, as em-fractions (so the model knows what spacing is already built in).
4. A learned embedding for each character identity — basically a small per-character "ID badge" the model learns over training. An "A" is told it is an "A", so it can pick up character-specific habits.

The network fuses these using **cross-attention**. Attention is an operation that lets every part of one input "look at" every part of another and pick out what's relevant. Cross-attention here means every region of the left glyph looks across at every region of the right glyph, weighing which interactions matter for the kern. This is the same mechanism that powers modern language models; it works well for spatial relationships too.

The encoder from stage 1 is **frozen** during stage 2 — its weights don't change. We only train the predictor on top.

The loss is **Huber loss**, which is just a forgiving way of measuring "how far off was the prediction." It behaves like a squared error for small mistakes (precise around zero) and like an absolute error for big mistakes (so a few weirdly large kerns in the data can't drag training off course).

- Script: `scripts/train_kern.py`
- Reference timing: in the example run, ~2 hours for 20 epochs on an A100. On a consumer GPU expect overnight.
- Output: the predictor checkpoint and the character vocabulary it learned.

### Stage 3 — Kern an actual font

`scripts/predict_kerning.py input.otf output.otf` does the obvious thing:

1. Opens the input font with fontTools.
2. Loops over every pair in a coverage set (default: A–Z, a–z, 0–9, common punctuation; overridable with `--coverage`).
3. Renders each glyph to an SDF on the fly, runs it through the encoder, then through the predictor.
4. Skips any prediction with magnitude below `--threshold-em` (default 0.005, i.e. half a percent of em) so the table stays clean.
5. Writes a fresh `kern` feature into GPOS and saves the new OTF.

**Caveat worth being honest about**: the script currently drops the input font's existing GPOS table before injecting the new kern feature. Fine for fonts that only use GPOS for kerning; in production this would also wipe ligatures, mark positioning, etc. The fix is to merge instead of replace — known issue, not done yet.

The `out/` folder of this repo contains a few example outputs and a side-by-side visual comparison image you can look at.

## Reference results

Measured in the example run on validation fonts (fonts the model never saw during training):

- **Mean absolute error of 0.30% em** across all pairs (zero and non-zero combined).
- **Mean absolute error of 0.64% em** on the non-zero pairs only — the harder case, since the model has to commit to a real value instead of just guessing "near zero."
- On a hand-picked sample of classic Latin pairs in one font, the median error is around **1.4% em**.

For context: a designer's kern is typically in the 1–5% em range, so on average we're within roughly a quarter to a half of a typical kern's worth. The output OTFs look noticeably better than the unkerned originals when set on screen, but they don't yet match a hand-kerned font on tricky pairs (display weights, decorative shapes, mixed-case oddities).

## Reference implementation layout

The paths below are how this repo is organised. If you reimplement, your layout can look completely different — only the four scripts and the stages they correspond to really matter.

```
<your-otfs>/              source fonts (input)
data/
  glyphs/<font>/*.npy     SDFs, one per glyph
  glyphs/<font>/metrics.json  LSB / RSB / advance / UPM per glyph
  pairs.parquet           all training pairs + their kern_em
  font_index.json         per-font metadata
scripts/
  extract_data.py         stage 0: render SDFs + extract GPOS kerns
  train_ae.py             stage 1: train the glyph autoencoder
  train_kern.py           stage 2: train the kerning predictor
  predict_kerning.py      stage 3: input.otf → kerned output.otf
checkpoints/
  ae/best.pt              trained autoencoder
  kern/best.pt            trained kerning predictor
  kern/char_vocab.json    character vocabulary used at inference
out/                      example kerned OTFs produced by the pipeline
environment.yml           conda environment (PyTorch + CUDA + fontTools)
```

## What's left

- Close the remaining quality gap, especially on display weights and unusual shapes.
- Extend coverage beyond basic Latin to diacritics and other scripts.
- Merge into existing GPOS instead of replacing it, so non-kern features (ligatures, mark positioning) survive.
- Package as a single CLI that runs on consumer hardware — the original end goal.
