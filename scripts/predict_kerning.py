"""
Inference: take an OTF, predict kerning for the curated Latin coverage set,
and write a new OTF with the predictions injected as a `kern` feature.

The input font's GPOS table is dropped before injection to avoid duplicate
kerning. The dataset's trial fonts use GPOS primarily for kerning, so this is
acceptable. Production use on fonts with other GPOS features (ligatures, mark
positioning) would need a more surgical replacement.

Usage:
    python scripts/predict_kerning.py input.otf output.otf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import freetype
import numpy as np
import torch
from fontTools.feaLib.builder import addOpenTypeFeatures
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import Image
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).parent))
from train_ae import AE
from train_kern import KerningPredictor

COVERAGE_CHARS = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    ".,;:!?'\"()-"
)
THRESHOLD_EM = 0.005
RENDER_PX = 512
OUT_PX = 128
UNK_IDX = 0


def render_sdf(face: freetype.Face, char_code: int) -> np.ndarray | None:
    face.set_pixel_sizes(0, RENDER_PX)
    face.load_char(char_code, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
    bm = face.glyph.bitmap
    if bm.rows == 0 or bm.width == 0:
        return None
    buf = np.frombuffer(bytes(bm.buffer), dtype=np.uint8)
    arr = buf.reshape(bm.rows, bm.pitch)[:, : bm.width].copy()
    mask = arr > 0
    if not mask.any():
        return None
    h, w = mask.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = mask.astype(np.uint8) * 255
    pil = Image.fromarray(canvas).resize((OUT_PX, OUT_PX), Image.BILINEAR)
    m = np.asarray(pil) > 127
    if not m.any():
        return None
    inside = distance_transform_edt(m)
    outside = distance_transform_edt(~m)
    sdf_px = outside - inside
    return np.clip(sdf_px / (OUT_PX / 2.0), -1.0, 1.0).astype(np.float32)


def get_metrics(tt: TTFont, glyph_name: str, upm: int) -> tuple[float, float] | None:
    hmtx = tt["hmtx"].metrics
    advance, _ = hmtx.get(glyph_name, (upm, 0))
    pen = BoundsPen(tt.getGlyphSet())
    try:
        tt.getGlyphSet()[glyph_name].draw(pen)
    except Exception:
        return None
    if pen.bounds is None:
        return None
    xmin, _, xmax, _ = pen.bounds
    return xmin / upm, (advance - xmax) / upm  # lsb_em, rsb_em


def load_models(ae_ckpt_path: str, kern_ckpt_path: str, device: torch.device):
    ae_ckpt = torch.load(ae_ckpt_path, map_location=device, weights_only=False)
    kern_ckpt = torch.load(kern_ckpt_path, map_location=device, weights_only=False)
    ae = AE(ae_ckpt["z_dim"]).to(device)
    ae.load_state_dict(ae_ckpt["model"])
    model = KerningPredictor(
        ae.enc, kern_ckpt["vocab_size"],
        d_model=kern_ckpt["d_model"],
        nhead=kern_ckpt["nhead"],
        nlayers=kern_ckpt["nlayers"],
    ).to(device).eval()
    model.load_state_dict(kern_ckpt["model"])
    c2i = {int(k): v for k, v in kern_ckpt["char_vocab"].items()}
    return model, c2i


def predict_for_font(
    font_in: str, model: KerningPredictor, c2i: dict[int, int],
    coverage: str, threshold_em: float, batch: int, device: torch.device,
) -> tuple[list[tuple[str, str, int]], int, int]:
    """Predict kerning. Returns (rows, upm, n_chars_present)."""
    tt = TTFont(font_in)
    upm = tt["head"].unitsPerEm
    cmap = tt.getBestCmap()
    face = freetype.Face(font_in)

    chars = sorted(set(coverage))
    sdfs: dict[str, torch.Tensor] = {}
    metrics: dict[str, tuple[float, float, str]] = {}  # lsb_em, rsb_em, glyph_name
    for ch in chars:
        cp = ord(ch)
        gname = cmap.get(cp)
        if gname is None:
            continue
        sdf = render_sdf(face, cp)
        if sdf is None:
            continue
        m = get_metrics(tt, gname, upm)
        if m is None:
            continue
        sdfs[ch] = torch.from_numpy(sdf)
        metrics[ch] = (*m, gname)

    ramp = torch.linspace(0, 1, OUT_PX)
    right_mask = ramp.unsqueeze(0).expand(OUT_PX, OUT_PX).contiguous()
    left_mask = 1.0 - right_mask

    pairs = [(l, r) for l in sdfs for r in sdfs]
    rows: list[tuple[str, str, int]] = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch):
            b = pairs[i : i + batch]
            x_l = torch.stack([torch.stack([sdfs[l], right_mask], dim=0) for l, _ in b])
            x_r = torch.stack([torch.stack([sdfs[r], left_mask], dim=0) for _, r in b])
            c_l = torch.tensor([c2i.get(ord(l), UNK_IDX) for l, _ in b], dtype=torch.long)
            c_r = torch.tensor([c2i.get(ord(r), UNK_IDX) for _, r in b], dtype=torch.long)
            sc = torch.tensor(
                [[metrics[l][1], metrics[r][0]] for l, r in b], dtype=torch.float32,
            )
            x_l, x_r, c_l, c_r, sc = (t.to(device) for t in (x_l, x_r, c_l, c_r, sc))
            if device.type == "cuda":
                with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                    pred = model(x_l, x_r, c_l, c_r, sc).float().cpu().numpy()
            else:
                pred = model(x_l, x_r, c_l, c_r, sc).float().cpu().numpy()
            for (l, r), p in zip(b, pred):
                if abs(p) < threshold_em:
                    continue
                k = int(round(p * upm))
                if k == 0:
                    continue
                rows.append((metrics[l][2], metrics[r][2], k))
    return rows, upm, len(sdfs)


def inject_kern_feature(font_in: str, font_out: str, rows: list[tuple[str, str, int]]):
    tt = TTFont(font_in)
    if "GPOS" in tt:
        del tt["GPOS"]
    fea_lines = [
        "languagesystem DFLT dflt;",
        "languagesystem latn dflt;",
        "",
        "feature kern {",
    ]
    for gl, gr, k in rows:
        fea_lines.append(f"    pos {gl} {gr} {k};")
    fea_lines.append("} kern;")
    fea = "\n".join(fea_lines)
    fea_path = Path(font_out).with_suffix(".kern.fea")
    fea_path.write_text(fea)
    addOpenTypeFeatures(tt, str(fea_path))
    tt.save(font_out)
    return fea_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("font_in")
    ap.add_argument("font_out")
    ap.add_argument("--ae-ckpt", default="checkpoints/ae/best.pt")
    ap.add_argument("--kern-ckpt", default="checkpoints/kern/best.pt")
    ap.add_argument("--coverage", default=None, help="Override coverage chars")
    ap.add_argument("--threshold-em", type=float, default=THRESHOLD_EM)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, c2i = load_models(args.ae_ckpt, args.kern_ckpt, device)

    coverage = args.coverage or COVERAGE_CHARS
    rows, upm, n_chars = predict_for_font(
        args.font_in, model, c2i, coverage, args.threshold_em, args.batch, device,
    )
    print(f"Coverage: {n_chars}/{len(set(coverage))} chars present in font  (UPM={upm})")
    print(f"Predicting {n_chars * n_chars:,} pairs → emitting {len(rows):,} above ±{args.threshold_em:.4f} em")

    fea_path = inject_kern_feature(args.font_in, args.font_out, rows)
    print(f"Saved: {args.font_out}")
    print(f"FEA:   {fea_path}")


if __name__ == "__main__":
    main()
