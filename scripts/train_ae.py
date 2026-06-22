"""
Train the 2-channel SDF autoencoder.

Input: 2x128x128 — channel 0 is the glyph SDF, channel 1 is a side-attention mask
(horizontal ramp, random side per sample).
Output: 1x128x128 — reconstructed SDF (the mask is conditioning, not a target).
Loss: L1 on SDF.

Train/val split: by font (val fonts are held out).
The encoder later exposes its pre-bottleneck feature map (8x8x256) for the
cross-attention kerning predictor.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ---------- Data ----------

class GlyphSDFDataset(Dataset):
    """Loads a list of .npy SDFs, attaches a random-side mask channel at __getitem__."""

    def __init__(self, paths: list[Path], augment_side: bool = True):
        self.paths = paths
        self.augment_side = augment_side
        ramp = torch.linspace(0.0, 1.0, 128)
        self._right_mask = ramp.unsqueeze(0).expand(128, 128).contiguous()  # 0→1 left→right
        self._left_mask = 1.0 - self._right_mask

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        sdf = np.load(self.paths[idx]).astype(np.float32)
        sdf_t = torch.from_numpy(sdf).unsqueeze(0)  # 1×128×128
        if self.augment_side:
            side_right = random.random() < 0.5
        else:
            side_right = idx % 2 == 0
        mask = self._right_mask if side_right else self._left_mask
        x = torch.cat([sdf_t, mask.unsqueeze(0)], dim=0)  # 2×128×128
        return x, sdf_t


def split_fonts(data_root: Path, val_size: int, seed: int) -> tuple[list[str], list[str]]:
    fonts = sorted(p.name for p in (data_root / "glyphs").iterdir() if p.is_dir())
    rng = random.Random(seed)
    shuffled = fonts[:]
    rng.shuffle(shuffled)
    val = sorted(shuffled[:val_size])
    train = sorted(shuffled[val_size:])
    return train, val


def collect_paths(data_root: Path, fonts: list[str]) -> list[Path]:
    paths: list[Path] = []
    for f in fonts:
        paths.extend((data_root / "glyphs" / f).glob("*.npy"))
    return paths


# ---------- Model ----------

class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, down: bool = True):
        super().__init__()
        if down:
            self.conv = nn.Conv2d(in_c, out_c, 4, stride=2, padding=1)
        else:
            self.conv = nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1)
        self.norm = nn.GroupNorm(min(8, out_c), out_c)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class Encoder(nn.Module):
    """2x128x128 -> z (B, z_dim) and pre-bottleneck feats (B, 256, 8, 8)."""

    def __init__(self, z_dim: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            ConvBlock(2, 32),     # 64
            ConvBlock(32, 64),    # 32
            ConvBlock(64, 128),   # 16
            ConvBlock(128, 256),  # 8
        )
        self.flat = nn.Flatten()
        self.head = nn.Linear(256 * 8 * 8, z_dim)

    def forward(self, x, return_feats: bool = False):
        feats = self.body(x)
        z = self.head(self.flat(feats))
        if return_feats:
            return z, feats
        return z


class Decoder(nn.Module):
    """z (B, z_dim) -> 1x128x128 SDF in [-1, 1]."""

    def __init__(self, z_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(z_dim, 256 * 8 * 8)
        self.body = nn.Sequential(
            ConvBlock(256, 128, down=False),  # 16
            ConvBlock(128, 64, down=False),   # 32
            ConvBlock(64, 32, down=False),    # 64
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),  # 128
        )

    def forward(self, z):
        x = self.proj(z).view(-1, 256, 8, 8)
        return torch.tanh(self.body(x))


class AE(nn.Module):
    def __init__(self, z_dim: int = 128):
        super().__init__()
        self.enc = Encoder(z_dim)
        self.dec = Decoder(z_dim)

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


# ---------- Train loop ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="checkpoints/ae")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--z-dim", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-fonts", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="quick run for testing")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_fonts, val_fonts = split_fonts(data_root, args.val_fonts, args.seed)
    train_paths = collect_paths(data_root, train_fonts)
    val_paths = collect_paths(data_root, val_fonts)

    if args.smoke:
        train_paths = train_paths[:2048]
        val_paths = val_paths[:512]
        args.epochs = 2

    print(f"train: {len(train_paths):,} glyphs from {len(train_fonts)} fonts")
    print(f"val:   {len(val_paths):,} glyphs from {len(val_fonts)} fonts")

    train_ds = GlyphSDFDataset(train_paths, augment_side=True)
    val_ds = GlyphSDFDataset(val_paths, augment_side=False)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
    )

    device = torch.device("cuda")
    model = AE(args.z_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader))

    (out_dir / "split.json").write_text(json.dumps(
        {"train_fonts": train_fonts, "val_fonts": val_fonts, "seed": args.seed}, indent=2,
    ))

    best_val = float("inf")
    for epoch in range(args.epochs):
        model.train()
        train_loss_run = []
        pbar = tqdm(train_loader, desc=f"ep {epoch+1}/{args.epochs}")
        for x, target_sdf in pbar:
            x = x.to(device, non_blocking=True)
            target_sdf = target_sdf.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                recon, _ = model(x)
                loss = F.l1_loss(recon, target_sdf)
            loss.backward()
            opt.step()
            sched.step()
            train_loss_run.append(loss.item())
            if len(train_loss_run) % 20 == 0:
                pbar.set_postfix(l1=f"{np.mean(train_loss_run[-50:]):.4f}",
                                 lr=f"{sched.get_last_lr()[0]:.2e}")

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, target_sdf in val_loader:
                x = x.to(device, non_blocking=True)
                target_sdf = target_sdf.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    recon, _ = model(x)
                    val_losses.append(F.l1_loss(recon, target_sdf).item())
        val_loss = float(np.mean(val_losses))
        train_loss = float(np.mean(train_loss_run))
        print(f"ep {epoch+1}: train_l1={train_loss:.4f}  val_l1={val_loss:.4f}")

        ckpt = {
            "epoch": epoch + 1, "model": model.state_dict(),
            "z_dim": args.z_dim, "val_loss": val_loss, "train_loss": train_loss,
        }
        torch.save(ckpt, out_dir / "latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, out_dir / "best.pt")

    print(f"done. best val L1: {best_val:.4f}")


if __name__ == "__main__":
    main()
