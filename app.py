"""
Minimal Gradio app for the ML Kerning model.

Upload an unkerned OTF, type some text, see the kerned result side-by-side with
the original, and download the kerned OTF.

Usage:
    python app.py [--port 7860] [--share]
"""

from __future__ import annotations

import argparse
import base64
import html
import sys
import tempfile
import uuid
from pathlib import Path

import gradio as gr
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "scripts"))

from predict_kerning import (  # noqa: E402
    COVERAGE_CHARS,
    THRESHOLD_EM,
    inject_kern_feature,
    load_models,
    predict_for_font,
)

DEFAULT_AE = ROOT / "checkpoints" / "ae" / "best.pt"
DEFAULT_KERN = ROOT / "checkpoints" / "kern" / "best.pt"
PREVIEW_SIZE_PX = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, c2i = load_models(str(DEFAULT_AE), str(DEFAULT_KERN), device)

TMP_DIR = Path(tempfile.gettempdir()) / "kerning_ml_app"
TMP_DIR.mkdir(exist_ok=True)

EMPTY_HTML = (
    "<div style='padding:24px;color:#888;font-style:italic;'>"
    "Upload an OTF and type some text."
    "</div>"
)


def _font_face_html(font_path: str | None, text: str) -> str:
    if not font_path or not Path(font_path).exists() or not text:
        return EMPTY_HTML
    data = Path(font_path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    family = f"kml-{uuid.uuid4().hex[:10]}"
    safe = html.escape(text).replace("\n", "<br>")
    return f"""
<style>
@font-face {{
    font-family: '{family}';
    src: url(data:font/otf;base64,{b64}) format('opentype');
}}
</style>
<div style="
    font-family: '{family}', serif;
    font-size: {PREVIEW_SIZE_PX}px;
    line-height: 1.15;
    padding: 24px;
    background: #fff;
    color: #111;
    border: 1px solid #ddd;
    border-radius: 6px;
    font-kerning: normal;
    font-feature-settings: 'kern' 1;
    word-break: break-word;
">{safe}</div>
"""


def kern_font(font_in_path: str | None, text: str):
    if not font_in_path:
        return None, None, EMPTY_HTML, EMPTY_HTML
    out_path = TMP_DIR / f"{Path(font_in_path).stem}__kerned_{uuid.uuid4().hex[:8]}.otf"
    rows, _upm, _n = predict_for_font(
        font_in_path, model, c2i, COVERAGE_CHARS, THRESHOLD_EM, 512, device,
    )
    inject_kern_feature(font_in_path, str(out_path), rows)
    orig_html = _font_face_html(font_in_path, text)
    kerned_html = _font_face_html(str(out_path), text)
    return str(out_path), str(out_path), orig_html, kerned_html


def rerender_text(font_in_path: str | None, kerned_path: str | None, text: str):
    return _font_face_html(font_in_path, text), _font_face_html(kerned_path, text)


with gr.Blocks(title="ML Kerning") as demo:
    gr.Markdown("# ML Kerning")
    gr.Markdown(
        "Upload an unkerned OTF and type some text. "
        "The app predicts kerning, renders both versions, and lets you download the kerned OTF."
    )

    kerned_state = gr.State(None)

    with gr.Row():
        font_in = gr.File(
            label="Unkerned OTF",
            file_types=[".otf", ".ttf"],
            type="filepath",
        )
        font_out = gr.File(
            label="Kerned OTF (download)",
            interactive=False,
        )

    text = gr.Textbox(
        label="Sample text",
        value="AVATAR Type",
        lines=1,
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("**Original (unkerned)**")
            preview_orig = gr.HTML(value=EMPTY_HTML)
        with gr.Column():
            gr.Markdown("**Kerned**")
            preview_kern = gr.HTML(value=EMPTY_HTML)

    font_in.change(
        kern_font,
        inputs=[font_in, text],
        outputs=[font_out, kerned_state, preview_orig, preview_kern],
    )
    text.change(
        rerender_text,
        inputs=[font_in, kerned_state, text],
        outputs=[preview_orig, preview_kern],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860, help="Server port")
    ap.add_argument("--share", action="store_true", help="Create a public share link")
    args = ap.parse_args()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
