# ml_kerning

Predict kerning for an OTF with a small neural net, write the predictions back into the font, and try it out in a browser.

For a plain-language explanation of *what* this does and *how* it works, see [`project.md`](project.md).

## Setup

Everything runs inside a single conda environment. `environment.yml` covers all dependencies (PyTorch + CUDA 12.1, fontTools, freetype-py, gradio, huggingface_hub, etc.). 

```bash
conda env create -f environment.yml
conda activate ml_kerning
```

## Try the trained model

If you just want to test the model on your own fonts, you don't need to train anything — grab the released checkpoints and launch the Gradio app.

### 1. Download the checkpoints from Hugging Face

The model is hosted at [neomausen/kerning_ml](https://huggingface.co/neomausen/kerning_ml) (private repo — you need an account with access and a token).

```bash
huggingface-cli login   # paste a read token when prompted

huggingface-cli download neomausen/kerning_ml \
    --local-dir checkpoints
```

This places the files at:

```
checkpoints/ae/best.pt
checkpoints/kern/best.pt
checkpoints/kern/char_vocab.json
```

— exactly where `app.py` and `scripts/predict_kerning.py` expect them.

### 2. Launch the app

```bash
python app.py                       # http://localhost:7860
python app.py --port 8000           # custom port
python app.py --share               # public gradio.live share link
```

Upload an unkerned OTF, type some text, and the app renders the original and the kerned version side-by-side. You can also download the kerned OTF.

### 3. Or run inference from the command line

```bash
python scripts/predict_kerning.py input.otf output.otf
```

Options: `--coverage` to override which characters are kerned (default: A–Z, a–z, 0–9, common punctuation) and `--threshold-em` to drop predictions smaller than the given em-fraction.

## Train on your own data

If you want to retrain the model on your own collection of kerned OTFs (different scripts, different style range, more fonts), the pipeline has three stages.

### 0. Drop your OTFs into a folder

Put your source fonts in a folder of your choice (the default in `extract_data.py` is `caroline_trial_otf/`; override with `--otf-dir`). The more variety the better — different weights, widths, x-heights, both serif and sans. The fonts must contain hand-set kerning in their GPOS table; pairs without kerning are also used (sampled at a 5:1 ratio versus the real kerns).

### 1. Extract training data

Renders every glyph to a 128×128 SDF and pulls the existing GPOS kern pairs out of each font:

```bash
python scripts/extract_data.py                # full run
python scripts/extract_data.py --limit 3      # smoke test on 3 fonts
```

Outputs:

```
data/glyphs/<font>/*.npy             per-glyph SDFs
data/glyphs/<font>/metrics.json      advance / LSB / RSB / UPM
data/pairs.parquet                   all (font, left, right, kern_em) rows
data/font_index.json                 per-font metadata
```

### 2. Train the glyph autoencoder

A small CNN that learns to summarise glyph shapes from their SDFs. Stage 3 uses its frozen encoder as a feature extractor:

```bash
python scripts/train_ae.py --epochs 50 --batch 256 --workers 8
python scripts/train_ae.py --smoke            # quick sanity check
```

Output: `checkpoints/ae/best.pt` and `checkpoints/ae/split.json` (the train/val font split — stage 3 reuses it so you don't accidentally leak validation fonts).

### 3. Train the kerning predictor

A cross-attention head on top of the frozen autoencoder. Predicts kerning as an em-fraction for a given letter pair:

```bash
python scripts/train_kern.py --epochs 20 --batch 512 --workers 8
python scripts/train_kern.py --smoke
```

Output: `checkpoints/kern/best.pt` and `checkpoints/kern/char_vocab.json`.

After this, both `app.py` and `scripts/predict_kerning.py` will pick up your trained checkpoints automatically.

## Hardware

Training was done on a single NVIDIA A100 (80 GB). Reference timings: ~5 minutes for the autoencoder (50 epochs), ~2 hours for the kerning predictor (20 epochs). The models are small enough to train on a consumer GPU (8 GB+), just slower. Inference and the app run on CPU as well (slower but functional).

## Repo layout

```
app.py                       Gradio app for interactive testing
environment.yml              conda environment spec
project.md                   plain-language explanation of the approach
scripts/
  extract_data.py            stage 1: render SDFs + extract GPOS kerns
  train_ae.py                stage 2: train the glyph autoencoder
  train_kern.py              stage 3: train the kerning predictor
  predict_kerning.py         CLI: input.otf -> kerned output.otf
checkpoints/                 trained weights (populated by download or training)
data/                        extracted SDFs and pair tables
```
