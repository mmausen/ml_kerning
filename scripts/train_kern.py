"""
Train the kerning predictor on top of the frozen AE encoder.

Per pair:
  encode(left_sdf, right-side mask)  → 8x8x256 feats → 64 tokens
  encode(right_sdf, left-side mask)  → 8x8x256 feats → 64 tokens
  add positional + side + char-id embeddings to each set of tokens
  concat into 128 tokens, run small Transformer, mean-pool
  concat [pooled, rsb_l_em, lsb_r_em] → MLP → predicted kern_em

Loss: Huber on kern_em. Encoder is frozen.
Train/val split follows the AE split (by font).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from train_ae import AE, Encoder

UNK_IDX = 0


# ---------- Data ----------

class GlyphCache:
    """All SDFs in RAM as float16 tensors keyed by (font_id, codepoint)."""

    def __init__(self, glyph_root: Path, fonts: set[str]):
        self.data: dict[tuple[str, int], torch.Tensor] = {}
        for font_id in fonts:
            d = glyph_root / font_id
            if not d.exists():
                continue
            for p in d.glob("*.npy"):
                cp = int(p.stem, 16)
                self.data[(font_id, cp)] = torch.from_numpy(np.load(p))  # float16

    def __contains__(self, key):
        return key in self.data

    def get(self, font_id: str, cp: int) -> torch.Tensor:
        return self.data[(font_id, cp)]


class KerningPairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache: GlyphCache, c2i: dict[int, int]):
        # Filter pairs whose glyphs are missing from the cache (shouldn't happen).
        keep = df.apply(lambda r: (r.font_id, int(r.left_cp)) in cache
                                  and (r.font_id, int(r.right_cp)) in cache, axis=1)
        self.df = df[keep].reset_index(drop=True)
        self.cache = cache
        self.c2i = c2i
        ramp = torch.linspace(0.0, 1.0, 128)
        self.right_mask = ramp.unsqueeze(0).expand(128, 128).contiguous()
        self.left_mask = 1.0 - self.right_mask

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        sdf_l = self.cache.get(r.font_id, int(r.left_cp)).to(torch.float32)
        sdf_r = self.cache.get(r.font_id, int(r.right_cp)).to(torch.float32)
        # Left glyph: encoder sees its right side (channel mask = right ramp)
        x_l = torch.stack([sdf_l, self.right_mask], dim=0)
        x_r = torch.stack([sdf_r, self.left_mask], dim=0)
        cl = self.c2i.get(int(r.left_cp), UNK_IDX)
        cr = self.c2i.get(int(r.right_cp), UNK_IDX)
        scalars = torch.tensor([r.rsb_l_em, r.lsb_r_em], dtype=torch.float32)
        target = torch.tensor(r.kern_em, dtype=torch.float32)
        return x_l, x_r, cl, cr, scalars, target


def build_vocab(train_df: pd.DataFrame) -> dict[int, int]:
    cps = sorted(set(train_df.left_cp.tolist()) | set(train_df.right_cp.tolist()))
    return {cp: i + 1 for i, cp in enumerate(cps)}  # 0 reserved for UNK


# ---------- Model ----------

class KerningPredictor(nn.Module):
    def __init__(self, encoder: Encoder, vocab_size: int,
                 d_model: int = 256, nhead: int = 8, nlayers: int = 2):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.feat_proj = nn.Conv2d(256, d_model, 1)
        self.pos_emb = nn.Parameter(torch.randn(64, d_model) * 0.02)
        self.side_emb = nn.Embedding(2, d_model)
        self.char_emb = nn.Embedding(vocab_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.head = nn.Sequential(
            nn.Linear(d_model + 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def _encode(self, x):
        with torch.no_grad():
            _, feats = self.encoder(x, return_feats=True)  # B, 256, 8, 8
        feats = self.feat_proj(feats)                       # B, d, 8, 8
        return feats.flatten(2).transpose(1, 2)             # B, 64, d

    def forward(self, x_l, x_r, c_l, c_r, scalars):
        t_l = self._encode(x_l)
        t_r = self._encode(x_r)
        pos = self.pos_emb.unsqueeze(0)
        sl = self.side_emb(torch.zeros_like(c_l)).unsqueeze(1)
        sr = self.side_emb(torch.ones_like(c_r)).unsqueeze(1)
        cl = self.char_emb(c_l).unsqueeze(1)
        cr = self.char_emb(c_r).unsqueeze(1)
        t_l = t_l + pos + sl + cl
        t_r = t_r + pos + sr + cr
        tokens = torch.cat([t_l, t_r], dim=1)
        z = self.transformer(tokens)
        pooled = z.mean(dim=1)
        h = torch.cat([pooled, scalars], dim=-1)
        return self.head(h).squeeze(-1)


# ---------- Train ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--ae-ckpt", default="checkpoints/ae/best.pt")
    ap.add_argument("--ae-split", default="checkpoints/ae/split.json")
    ap.add_argument("--out", default="checkpoints/kern")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--nlayers", type=int, default=2)
    ap.add_argument("--huber-delta", type=float, default=0.02)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(Path(args.ae_split).read_text())
    train_fonts = set(split["train_fonts"])
    val_fonts = set(split["val_fonts"])

    df = pd.read_parquet(data_root / "pairs.parquet")
    train_df = df[df.font_id.isin(train_fonts)].reset_index(drop=True)
    val_df = df[df.font_id.isin(val_fonts)].reset_index(drop=True)

    if args.smoke:
        train_df = train_df.sample(n=8192, random_state=0).reset_index(drop=True)
        val_df = val_df.sample(n=2048, random_state=0).reset_index(drop=True)
        args.epochs = 2

    print(f"train pairs: {len(train_df):,} from {len(train_fonts)} fonts")
    print(f"val pairs:   {len(val_df):,} from {len(val_fonts)} fonts")

    print("Loading glyph cache...")
    cache = GlyphCache(data_root / "glyphs", train_fonts | val_fonts)
    print(f"  cached {len(cache.data):,} glyphs")

    c2i = build_vocab(train_df)
    vocab_size = len(c2i) + 1
    print(f"  char vocab: {vocab_size} (incl. UNK)")

    train_ds = KerningPairDataset(train_df, cache, c2i)
    val_ds = KerningPairDataset(val_df, cache, c2i)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    device = torch.device("cuda")
    ae_ckpt = torch.load(args.ae_ckpt, map_location=device, weights_only=False)
    ae = AE(ae_ckpt["z_dim"]).to(device)
    ae.load_state_dict(ae_ckpt["model"])

    model = KerningPredictor(
        ae.enc, vocab_size,
        d_model=args.d_model, nhead=args.nhead, nlayers=args.nlayers,
    ).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable params: {n_trainable:,}")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * len(train_loader),
    )

    (out_dir / "char_vocab.json").write_text(
        json.dumps({str(k): v for k, v in c2i.items()}, indent=2)
    )

    best_val = float("inf")
    for epoch in range(args.epochs):
        model.train()
        model.encoder.eval()  # keep encoder in eval mode
        run = []
        pbar = tqdm(train_loader, desc=f"ep {epoch+1}/{args.epochs}")
        for x_l, x_r, c_l, c_r, sc, tgt in pbar:
            x_l = x_l.to(device, non_blocking=True)
            x_r = x_r.to(device, non_blocking=True)
            c_l = c_l.to(device, non_blocking=True)
            c_r = c_r.to(device, non_blocking=True)
            sc = sc.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x_l, x_r, c_l, c_r, sc)
                loss = F.huber_loss(pred, tgt, delta=args.huber_delta)
            loss.backward()
            opt.step()
            sched.step()
            run.append(loss.item())
            if len(run) % 30 == 0:
                pbar.set_postfix(huber=f"{np.mean(run[-50:]):.5f}",
                                 lr=f"{sched.get_last_lr()[0]:.2e}")

        model.eval()
        vh, vmae, vmae_nz, n_close = [], [], [], 0
        n_total, n_nz = 0, 0
        with torch.no_grad():
            for x_l, x_r, c_l, c_r, sc, tgt in val_loader:
                x_l, x_r = x_l.to(device), x_r.to(device)
                c_l, c_r = c_l.to(device), c_r.to(device)
                sc, tgt = sc.to(device), tgt.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(x_l, x_r, c_l, c_r, sc).float()
                err = (pred - tgt).abs()
                vh.append(F.huber_loss(pred, tgt, delta=args.huber_delta).item())
                vmae.append(err.mean().item())
                mask_nz = tgt.abs() > 1e-6
                if mask_nz.any():
                    vmae_nz.append(err[mask_nz].mean().item())
                    n_nz += int(mask_nz.sum().item())
                n_close += int((err < 0.005).sum().item())
                n_total += tgt.numel()

        vh_m = float(np.mean(vh))
        vmae_m = float(np.mean(vmae))
        vmae_nz_m = float(np.mean(vmae_nz)) if vmae_nz else float("nan")
        within = n_close / max(1, n_total)
        train_loss = float(np.mean(run))
        print(f"ep {epoch+1}: train_huber={train_loss:.5f}  val_huber={vh_m:.5f}  "
              f"val_mae_em={vmae_m:.5f}  val_mae_nz_em={vmae_nz_m:.5f}  within_0.005em={within:.3f}")

        ckpt = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "char_vocab": {str(k): v for k, v in c2i.items()},
            "vocab_size": vocab_size,
            "d_model": args.d_model, "nhead": args.nhead, "nlayers": args.nlayers,
            "ae_ckpt": str(args.ae_ckpt),
            "val_huber": vh_m, "val_mae_em": vmae_m, "val_mae_nz_em": vmae_nz_m,
        }
        torch.save(ckpt, out_dir / "latest.pt")
        if vh_m < best_val:
            best_val = vh_m
            torch.save(ckpt, out_dir / "best.pt")

    print(f"done. best val huber: {best_val:.5f}")


if __name__ == "__main__":
    main()
