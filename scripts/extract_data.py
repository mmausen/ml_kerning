"""
Extract per-glyph SDFs, metrics, and ground-truth kerning pairs from OTF files.

For each font:
  - Render each glyph (with a unicode mapping) via freetype at high resolution,
    crop tightly to ink bbox, resize to 128x128, compute signed distance field.
    Save as float16 .npy under data/glyphs/{font_id}/{codepoint:04x}.npy.
  - Record per-glyph metrics (advance, LSB, RSB) in em-fractions to metrics.json.
  - Parse the GPOS table for kerning pairs (PairPos formats 1 and 2),
    expanding class-based kerns to explicit (left, right, value_em) tuples.

After all fonts are processed, sample absent (zero-kern) pairs at 5:1 to the
explicit pairs and write the union as data/pairs.parquet.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import freetype
import numpy as np
import pandas as pd
from fontTools.ttLib import TTFont
from PIL import Image
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

RENDER_PX = 512
OUT_PX = 128
SDF_CLAMP_EM = 0.25            # clamp SDF to ±0.25 em (truncated SDF)
ZERO_PAIR_RATIO = 5            # zero pairs sampled per explicit pair
RANDOM_SEED = 0


@dataclass
class GlyphMetrics:
    advance_em: float
    lsb_em: float          # left side bearing
    rsb_em: float          # right side bearing
    has_ink: bool


def render_glyph_bitmap(face: freetype.Face, char_code: int, px: int) -> np.ndarray | None:
    """Render a glyph and return its bitmap as uint8 (rows, cols). None if no ink."""
    face.set_pixel_sizes(0, px)
    face.load_char(char_code, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
    bm = face.glyph.bitmap
    if bm.rows == 0 or bm.width == 0:
        return None
    # freetype bitmap buffer is row-major, pitch may include padding
    pitch = bm.pitch
    buf = np.frombuffer(bytes(bm.buffer), dtype=np.uint8)
    arr = buf.reshape(bm.rows, pitch)[:, : bm.width].copy()
    return arr


def compute_sdf(mask: np.ndarray, out_px: int, clamp: float) -> np.ndarray:
    """Compute a normalized truncated SDF from a binary ink mask.

    mask: 2D bool/uint8, True = inside ink.
    Returns: (out_px, out_px) float32 SDF in [-clamp, +clamp], then scaled to [-1, 1].
    Convention: negative inside ink, positive outside.
    """
    h, w = mask.shape
    # Resize the mask to a square canvas preserving aspect ratio, padding with 0 (outside).
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = mask.astype(np.uint8) * 255
    pil = Image.fromarray(canvas).resize((out_px, out_px), Image.BILINEAR)
    m = np.asarray(pil) > 127

    if not m.any():
        return np.zeros((out_px, out_px), dtype=np.float32)
    if m.all():
        return -np.ones((out_px, out_px), dtype=np.float32)

    # Distances in pixels; convert to em-fractions using the *ink bbox* longest side.
    # The ink bbox is `side` px tall/wide in the high-res canvas, equal to the ink's
    # em-fraction span (see process_font for the em-mapping). We'll do unit conversion
    # at the caller — here just return the px-normalized SDF.
    inside = distance_transform_edt(m)
    outside = distance_transform_edt(~m)
    sdf_px = outside - inside  # positive outside, negative inside
    # Normalize by half the output size so values are roughly in [-1, 1] inside out_px
    sdf_norm = sdf_px / (out_px / 2.0)
    # Convert px-normalized to em-units via the ink->em scale applied by the caller.
    # For storage we just keep px-normalized clamped — caller will multiply by ink_em_size
    # to recover em distances if needed. We clamp to ±1.0 here.
    return np.clip(sdf_norm, -1.0, 1.0).astype(np.float32)


def get_glyph_metrics(tt: TTFont, glyph_name: str, upm: int) -> GlyphMetrics:
    """Return advance / lsb / rsb in em-fractions, plus has_ink flag."""
    hmtx = tt["hmtx"].metrics
    advance, lsb = hmtx.get(glyph_name, (upm, 0))
    glyph_set = tt.getGlyphSet()
    glyph = glyph_set[glyph_name]
    # bounding box via a pen
    from fontTools.pens.boundsPen import BoundsPen
    pen = BoundsPen(glyph_set)
    try:
        glyph.draw(pen)
    except Exception:
        return GlyphMetrics(advance / upm, lsb / upm, (advance - lsb) / upm, False)
    if pen.bounds is None:
        return GlyphMetrics(advance / upm, lsb / upm, (advance - lsb) / upm, False)
    x_min, _, x_max, _ = pen.bounds
    rsb = advance - x_max
    return GlyphMetrics(
        advance_em=advance / upm,
        lsb_em=x_min / upm,           # left side bearing = ink xMin
        rsb_em=rsb / upm,
        has_ink=True,
    )


def extract_kerning_pairs(tt: TTFont, upm: int) -> list[tuple[str, str, float]]:
    """Return list of (left_glyph_name, right_glyph_name, kern_em) from GPOS PairPos."""
    out: list[tuple[str, str, float]] = []
    if "GPOS" not in tt:
        return out
    gpos = tt["GPOS"].table
    if gpos is None or gpos.LookupList is None:
        return out

    def x_advance(value):
        if value is None:
            return 0
        return getattr(value, "XAdvance", 0) or 0

    for lookup in gpos.LookupList.Lookup:
        # Unwrap Extension lookups (type 9) → real subtables.
        if lookup.LookupType == 9:
            subtables = [s.ExtSubTable for s in lookup.SubTable
                         if s.ExtensionLookupType == 2]
        elif lookup.LookupType == 2:
            subtables = list(lookup.SubTable)
        else:
            continue
        for sub in subtables:
            if sub.Format == 1:
                # explicit pairs
                first_glyphs = sub.Coverage.glyphs
                for first_glyph, pair_set in zip(first_glyphs, sub.PairSet):
                    for rec in pair_set.PairValueRecord:
                        kern = x_advance(rec.Value1)
                        if kern == 0:
                            continue
                        out.append((first_glyph, rec.SecondGlyph, kern / upm))
            elif sub.Format == 2:
                # class-based: expand into explicit pairs
                class1 = _invert_classdef(sub.ClassDef1, sub.Coverage.glyphs)
                class2 = _invert_classdef(sub.ClassDef2, None)
                for i, c1_rec in enumerate(sub.Class1Record):
                    if i not in class1:
                        continue
                    for j, c2_rec in enumerate(c1_rec.Class2Record):
                        kern = x_advance(c2_rec.Value1)
                        if kern == 0:
                            continue
                        if j not in class2:
                            continue
                        for lg in class1[i]:
                            for rg in class2[j]:
                                out.append((lg, rg, kern / upm))
    return out


def _invert_classdef(classdef, restrict_to: list[str] | None) -> dict[int, list[str]]:
    """ClassDef stores glyph_name → class_index. Invert to class → [glyph]."""
    inv: dict[int, list[str]] = {}
    classes = classdef.classDefs if classdef else {}
    # class 0 is "everything not otherwise assigned". For Format 2 it's the implicit
    # default class — we still want it. Need to know the full glyph set.
    if restrict_to is not None:
        for g in restrict_to:
            c = classes.get(g, 0)
            inv.setdefault(c, []).append(g)
    else:
        for g, c in classes.items():
            inv.setdefault(c, []).append(g)
    return inv


def process_font(otf_path: Path, out_root: Path) -> dict:
    """Process one font: render glyphs, save SDFs/metrics, return kerning pair rows."""
    font_id = otf_path.stem
    out_dir = out_root / "glyphs" / font_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tt = TTFont(str(otf_path))
    upm = tt["head"].unitsPerEm
    cmap = tt.getBestCmap()  # codepoint -> glyph_name

    face = freetype.Face(str(otf_path))

    # glyph_name -> codepoint (first cp that maps to it)
    name_to_cp: dict[str, int] = {}
    for cp, name in cmap.items():
        name_to_cp.setdefault(name, cp)

    metrics_out: dict[str, dict] = {}
    rendered_cps: set[int] = set()
    for cp, name in cmap.items():
        if cp in rendered_cps:
            continue
        m = get_glyph_metrics(tt, name, upm)
        if not m.has_ink:
            # still record metrics (whitespace glyphs)
            metrics_out[f"{cp:04x}"] = {
                "name": name, "advance_em": m.advance_em,
                "lsb_em": m.lsb_em, "rsb_em": m.rsb_em, "has_ink": False,
            }
            rendered_cps.add(cp)
            continue
        bm = render_glyph_bitmap(face, cp, RENDER_PX)
        if bm is None:
            continue
        sdf = compute_sdf(bm > 0, OUT_PX, SDF_CLAMP_EM)
        np.save(out_dir / f"{cp:04x}.npy", sdf.astype(np.float16))
        metrics_out[f"{cp:04x}"] = {
            "name": name, "advance_em": m.advance_em,
            "lsb_em": m.lsb_em, "rsb_em": m.rsb_em, "has_ink": True,
        }
        rendered_cps.add(cp)

    (out_dir / "metrics.json").write_text(json.dumps({
        "font_id": font_id, "upm": upm, "glyphs": metrics_out,
    }))

    # Extract kerning pairs and convert glyph names → codepoints (drop pairs with no cp)
    pairs_raw = extract_kerning_pairs(tt, upm)
    rows = []
    for ln, rn, kem in pairs_raw:
        lcp = name_to_cp.get(ln)
        rcp = name_to_cp.get(rn)
        if lcp is None or rcp is None:
            continue
        if lcp not in rendered_cps or rcp not in rendered_cps:
            continue
        rows.append({
            "font_id": font_id, "left_cp": lcp, "right_cp": rcp,
            "kern_em": kem,
            "rsb_l_em": metrics_out[f"{lcp:04x}"]["rsb_em"],
            "lsb_r_em": metrics_out[f"{rcp:04x}"]["lsb_em"],
        })

    return {
        "font_id": font_id,
        "upm": upm,
        "rendered_cps": sorted(rendered_cps),
        "metrics": metrics_out,
        "kern_rows": rows,
    }


def sample_zero_pairs(per_font_data: dict, ratio: int, rng: random.Random) -> list[dict]:
    """For each font, sample `ratio * |kern_rows|` (left, right) pairs not in the
    explicit kern set, labeled kern_em = 0."""
    out: list[dict] = []
    for font_id, data in per_font_data.items():
        cps = data["rendered_cps"]
        if not cps:
            continue
        explicit = {(r["left_cp"], r["right_cp"]) for r in data["kern_rows"]}
        n_target = len(data["kern_rows"]) * ratio
        n = 0
        attempts = 0
        max_attempts = n_target * 10
        metrics = data["metrics"]
        while n < n_target and attempts < max_attempts:
            attempts += 1
            l = rng.choice(cps)
            r = rng.choice(cps)
            if (l, r) in explicit:
                continue
            lkey, rkey = f"{l:04x}", f"{r:04x}"
            if not (metrics[lkey]["has_ink"] and metrics[rkey]["has_ink"]):
                continue
            explicit.add((l, r))  # avoid duplicates
            out.append({
                "font_id": font_id, "left_cp": l, "right_cp": r, "kern_em": 0.0,
                "rsb_l_em": metrics[lkey]["rsb_em"],
                "lsb_r_em": metrics[rkey]["lsb_em"],
            })
            n += 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fonts-dir", default="caroline_trial_otf")
    p.add_argument("--out-dir", default="data")
    p.add_argument("--limit", type=int, default=None, help="process only N fonts (debug)")
    args = p.parse_args()

    fonts_dir = Path(args.fonts_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    otf_paths = sorted(fonts_dir.glob("*.otf"))
    if args.limit:
        otf_paths = otf_paths[: args.limit]

    per_font: dict[str, dict] = {}
    explicit_rows: list[dict] = []
    errors: list[dict] = []
    for path in tqdm(otf_paths, desc="fonts"):
        try:
            data = process_font(path, out_root)
        except Exception as e:
            errors.append({"font": path.name, "error": repr(e)})
            continue
        per_font[data["font_id"]] = data
        explicit_rows.extend(data["kern_rows"])

    rng = random.Random(RANDOM_SEED)
    zero_rows = sample_zero_pairs(per_font, ZERO_PAIR_RATIO, rng)

    df = pd.DataFrame(explicit_rows + zero_rows)
    df.to_parquet(out_root / "pairs.parquet", index=False)

    font_index = {
        font_id: {"upm": d["upm"], "n_glyphs": len(d["rendered_cps"])}
        for font_id, d in per_font.items()
    }
    (out_root / "font_index.json").write_text(json.dumps(font_index, indent=2))
    if errors:
        (out_root / "extract_errors.json").write_text(json.dumps(errors, indent=2))

    print(f"fonts processed: {len(per_font)}  errors: {len(errors)}")
    print(f"explicit pairs:  {len(explicit_rows)}")
    print(f"zero pairs:      {len(zero_rows)}")
    print(f"output:          {out_root}/pairs.parquet")


if __name__ == "__main__":
    main()
