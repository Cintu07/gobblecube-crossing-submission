"""
Train a Helix-based pedestrian crossing predictor.

Usage:
    python train_crossing.py
    python train_crossing.py --epochs 60 --hidden 64 --batch 256 --lr 3e-3

Writes model.pkl on completion. Run python grade.py afterwards to validate.
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from helix import HelixCell

DATA = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"
HORIZONS = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
FW, FH = 1920.0, 1080.0
N_FEAT = 10
CLOCK_SPEEDS = (0.50, 0.80, 0.95, 0.999)
BCE_FLOOR = 0.2488
ADE_FLOOR = 49.80


def make_features(bbox_history, ego_speed, ego_yaw) -> np.ndarray:
    """Build (16, 10) feature array from raw list inputs."""
    bh = np.stack([np.asarray(b, dtype=np.float32) for b in bbox_history])  # (16, 4)
    cx = (bh[:, 0] + bh[:, 2]) * 0.5 / FW
    cy = (bh[:, 1] + bh[:, 3]) * 0.5 / FH
    w  = (bh[:, 2] - bh[:, 0]) / FW
    h  = (bh[:, 3] - bh[:, 1]) / FH

    # velocity: pad first step with 0
    vx = np.concatenate([[0.0], np.diff(cx)]).astype(np.float32)
    vy = np.concatenate([[0.0], np.diff(cy)]).astype(np.float32)
    # acceleration: pad first two steps with 0
    ax = np.concatenate([[0.0, 0.0], np.diff(vx)[1:]]).astype(np.float32)
    ay = np.concatenate([[0.0, 0.0], np.diff(vy)[1:]]).astype(np.float32)

    # ego motion (normalize to roughly 0-1)
    es = np.asarray(ego_speed, dtype=np.float32) / 30.0
    ey = np.asarray(ego_yaw,   dtype=np.float32) / 2.0

    return np.stack([cx, cy, w, h, vx, vy, ax, ay, es, ey], axis=1)  # (16, 10)


def make_traj_target(row) -> np.ndarray:
    """Returns (4, 4) normalized future bboxes."""
    scale = np.array([FW, FH, FW, FH], dtype=np.float32)
    return np.stack([np.asarray(row[col], dtype=np.float32) / scale
                     for col in HORIZONS], axis=0)  # (4, 4)


class CrossingDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        n = len(df)
        self.labels = df["will_cross_2s"].to_numpy(dtype=np.float32)

        bboxes = df["bbox_history"].tolist()
        speeds = df["ego_speed_history"].tolist()
        yaws   = df["ego_yaw_history"].tolist()

        self.features = np.stack([
            make_features(b, s, y)
            for b, s, y in zip(bboxes, speeds, yaws)
        ])  # (N, 16, 10)

        self.traj_gt = np.stack([
            make_traj_target(df.iloc[i]) for i in range(n)
        ])  # (N, 4, 4)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.features[idx]),
            torch.tensor(self.labels[idx]),
            torch.from_numpy(self.traj_gt[idx]),
        )


class HelixCrossing(nn.Module):
    def __init__(self, input_size=N_FEAT, hidden_size=64,
                 clock_speeds=CLOCK_SPEEDS, num_layers=2):
        super().__init__()
        n_bands = len(clock_speeds)
        hs = hidden_size + (n_bands - hidden_size % n_bands) % n_bands
        self.hs = hs
        self.num_layers = num_layers

        # Horizon offsets in frames (0.5s, 1.0s, 1.5s, 2.0s at ~15 fps)
        self.register_buffer('horizon_frames', torch.tensor([8.0, 15.0, 23.0, 30.0]))

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            self.cells.append(HelixCell(
                input_size=input_size if i == 0 else hs,
                hidden_size=hs,
                harmonics=[1, 2, 4, 8],
                use_spinor=True,
                clock_speeds=clock_speeds,
                quantization_strength=0.125,
            ))

        feat_size = hs * 3  # output + h_cos + h_sin
        N_SHORTCUT = 14   # direct spatial features bypassing Helix compression

        self.intent_head = nn.Sequential(
            nn.LayerNorm(feat_size + N_SHORTCUT),
            nn.Linear(feat_size + N_SHORTCUT, hs),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hs, 1),
        )
        self.traj_head = nn.Sequential(
            nn.LayerNorm(feat_size),
            nn.Linear(feat_size, hs),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hs, 16),   # 4 horizons x 4 coords (residual on CV prior)
        )

        for m in list(self.intent_head.modules()) + list(self.traj_head.modules()):
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Zero-init the output layer so the model starts at constant velocity
        nn.init.zeros_(self.traj_head[-1].weight)
        nn.init.zeros_(self.traj_head[-1].bias)

    def _cv_prior(self, x):
        """Constant-velocity bbox predictions at each horizon (normalized coords)."""
        cx = x[:, -1, 0]          # (B,)
        cy = x[:, -1, 1]
        w  = x[:, -1, 2]
        h  = x[:, -1, 3]
        vx = x[:, -4:, 4].mean(1) # mean of last 4 frames, already normalized
        vy = x[:, -4:, 5].mean(1)
        hf = self.horizon_frames   # (4,)
        dx = vx.unsqueeze(1) * hf  # (B, 4)
        dy = vy.unsqueeze(1) * hf
        x1 = (cx - w / 2).unsqueeze(1) + dx
        y1 = (cy - h / 2).unsqueeze(1) + dy
        x2 = (cx + w / 2).unsqueeze(1) + dx
        y2 = (cy + h / 2).unsqueeze(1) + dy
        return torch.stack([x1, y1, x2, y2], dim=2)  # (B, 4, 4)

    def forward(self, x):
        B = x.size(0)
        states = [torch.zeros(B, self.hs, device=x.device)
                  for _ in range(self.num_layers)]
        out = None
        h_cos = torch.zeros(B, self.hs, device=x.device)
        h_sin = torch.zeros(B, self.hs, device=x.device)

        for t in range(x.size(1)):
            step_in = x[:, t, :]
            for i, cell in enumerate(self.cells):
                step_in, states[i], _, h_cos, h_sin = cell(step_in, states[i])
            out = step_in

        feats = torch.cat([out, h_cos, h_sin], dim=-1)    # (B, hs*3)

        # Direct spatial shortcut — aspect ratio, velocity stats, position
        # These bypass Helix compression and give intent head raw discriminative signal
        ar      = x[:, -1, 3] / (x[:, -1, 2] + 1e-6)   # h/w aspect ratio (sideways=crossing)
        vx_std  = x[:, :, 4].std(1)                      # velocity variability (hesitation)
        vy_std  = x[:, :, 5].std(1)
        vx_mean = x[:, -8:, 4].mean(1)                   # recent lateral velocity
        vy_mean = x[:, -8:, 5].mean(1)
        cx_last = x[:, -1, 0]
        cy_last = x[:, -1, 1]
        speed   = torch.sqrt(vx_mean**2 + vy_mean**2)    # movement magnitude
        cx_disp = x[:, -1, 0] - x[:, 0, 0]              # total lateral displacement
        cy_disp = x[:, -1, 1] - x[:, 0, 1]              # total vertical displacement
        accel_x = x[:, -4:, 6].mean(1)                   # recent acceleration x
        accel_y = x[:, -4:, 7].mean(1)                   # recent acceleration y
        ego_spd = x[:, -1, 8]                            # current ego speed
        w_last  = x[:, -1, 2]                            # bbox width (size = proximity)
        shortcut = torch.stack([cx_last, cy_last, ar, vx_mean, vy_mean, vx_std, vy_std,
                                speed, cx_disp, cy_disp, accel_x, accel_y, ego_spd, w_last], dim=1)
        intent_logit = self.intent_head(torch.cat([feats, shortcut], dim=-1)).squeeze(-1)

        delta = self.traj_head(feats).view(B, 4, 4)        # residual on CV prior
        traj  = self._cv_prior(x) + delta                 # (B, 4, 4)
        return intent_logit, traj


def calibrated_bce(logits, targets, pos_weight=4.0):
    """Standard BCE with mild pos_weight. Focal over-corrects causing BCE inflation."""
    pw = torch.tensor(pos_weight, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)


def eval_score(model, loader, device):
    model.eval()
    all_intents, all_labels, all_pred, all_true = [], [], [], []
    with torch.no_grad():
        for feats, labels, traj_gt in loader:
            feats, labels, traj_gt = feats.to(device), labels.to(device), traj_gt.to(device)
            logit, traj_pred = model(feats)
            all_intents.append(torch.sigmoid(logit).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_pred.append(traj_pred.cpu().numpy())
            all_true.append(traj_gt.cpu().numpy())

    intents = np.concatenate(all_intents)
    labels  = np.concatenate(all_labels)
    pred    = np.concatenate(all_pred) * np.array([FW, FH, FW, FH])
    true    = np.concatenate(all_true) * np.array([FW, FH, FW, FH])

    intents = np.clip(intents, 1e-6, 1 - 1e-6)
    bce = -float(np.mean(labels * np.log(intents) + (1 - labels) * np.log(1 - intents)))
    ades = [np.hypot(
        (pred[:, i, 0] + pred[:, i, 2]) * 0.5 - (true[:, i, 0] + true[:, i, 2]) * 0.5,
        (pred[:, i, 1] + pred[:, i, 3]) * 0.5 - (true[:, i, 1] + true[:, i, 3]) * 0.5
    ).mean() for i in range(4)]
    mean_ade = float(np.mean(ades))
    composite = 0.5 * (bce / BCE_FLOOR) + 0.5 * (mean_ade / ADE_FLOOR)
    return composite, bce / BCE_FLOOR, mean_ade / ADE_FLOOR, mean_ade, ades


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading data...")
    train_df = pd.read_parquet(DATA / "train.parquet")
    dev_df   = pd.read_parquet(DATA / "dev.parquet")
    print(f"  train: {len(train_df):,}   dev: {len(dev_df):,}")
    print(f"  positive rate: train={train_df.will_cross_2s.mean():.3f}  dev={dev_df.will_cross_2s.mean():.3f}")

    print("Building datasets...")
    t0 = time.time()
    train_ds = CrossingDataset(train_df)
    dev_ds   = CrossingDataset(dev_df)
    print(f"  done in {time.time()-t0:.1f}s")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    dev_loader   = DataLoader(dev_ds,   batch_size=args.batch * 2, shuffle=False,
                              num_workers=0)

    model = HelixCrossing(hidden_size=args.hidden, num_layers=args.layers).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}  hidden={args.hidden}  layers={args.layers}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_score = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for feats, labels, traj_gt in train_loader:
            feats   = feats.to(device)
            labels  = labels.to(device)
            traj_gt = traj_gt.to(device)

            optimizer.zero_grad()
            intent_logit, traj_pred = model(feats)
            loss_intent = calibrated_bce(intent_logit, labels)
            loss_traj   = F.huber_loss(traj_pred, traj_gt, delta=0.10)
            loss = args.intent_w * loss_intent + args.traj_w * loss_traj
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            composite, intent_term, traj_term, mean_ade, ades = eval_score(model, dev_loader, device)
            ade_str = "  ".join(f"{a:.1f}" for a in ades)
            print(f"Epoch {epoch:3d}  train_loss={total_loss/len(train_loader):.4f}  "
                  f"score={composite:.4f} (intent={intent_term:.3f} traj={traj_term:.3f})  "
                  f"ADE [{ade_str}] px")
            tracked = traj_term if args.traj_only else composite
            if tracked < best_score:
                best_score = tracked
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  -> best traj={traj_term:.4f} composite={composite:.4f}")

    out_path = Path(__file__).parent / args.output
    print(f"\nBest tracked score: {best_score:.4f}")
    with open(out_path, "wb") as f:
        pickle.dump({
            "type": "helix_crossing",
            "hidden_size": args.hidden,
            "num_layers": args.layers,
            "state_dict": best_state,
        }, f)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",    type=int,   default=60)
    parser.add_argument("--hidden",    type=int,   default=64)
    parser.add_argument("--layers",    type=int,   default=2)
    parser.add_argument("--batch",     type=int,   default=256)
    parser.add_argument("--lr",        type=float, default=3e-3)
    parser.add_argument("--intent_w",  type=float, default=3.0)
    parser.add_argument("--traj_w",    type=float, default=2.0)
    parser.add_argument("--traj_only", action="store_true",
                        help="Select best checkpoint by traj_term, not composite")
    parser.add_argument("--output",    type=str,   default="model.pkl")
    train(parser.parse_args())
