"""Submission entry point.

Contract (do NOT change the signature):
    predict(request: dict) -> dict

Input: one request dict (keys below). Output: a dict with intent probability
and 4 future bounding boxes.

Request keys (all required):
    ped_id                str
    frame_w, frame_h      int
    time_of_day, weather, location   str  (may be empty strings)
    ego_available         bool
    bbox_history          list[16][4]  past bboxes [x1,y1,x2,y2] oldest->current
    ego_speed_history     list[16]  ego speeds m/s
    ego_yaw_history       list[16]  yaw rates rad/s
    requested_at_frame    int

Output keys (all required):
    intent                float in [0, 1]
    bbox_500ms            [x1,y1,x2,y2]
    bbox_1000ms           [x1,y1,x2,y2]
    bbox_1500ms           [x1,y1,x2,y2]
    bbox_2000ms           [x1,y1,x2,y2]
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from helix import HelixCell

MODEL_PATH = Path(__file__).parent / "model.pkl"
HORIZON_KEYS = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
HORIZONS_FRAMES = [8, 15, 23, 30]
FW, FH = 1920.0, 1080.0
N_FEAT = 10
CLOCK_SPEEDS = (0.50, 0.80, 0.95, 0.999)

_cached_model = None


class HelixCrossing(nn.Module):
    def __init__(self, hidden_size=64, clock_speeds=CLOCK_SPEEDS, num_layers=2, n_shortcut=0):
        super().__init__()
        n_bands = len(clock_speeds)
        hs = hidden_size + (n_bands - hidden_size % n_bands) % n_bands
        self.hs = hs
        self.num_layers = num_layers
        self.n_shortcut = n_shortcut

        self.register_buffer('horizon_frames', torch.tensor([8.0, 15.0, 23.0, 30.0]))

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            self.cells.append(HelixCell(
                input_size=N_FEAT if i == 0 else hs,
                hidden_size=hs,
                harmonics=[1, 2, 4, 8],
                use_spinor=True,
                clock_speeds=clock_speeds,
                quantization_strength=0.125,
            ))

        feat_size = hs * 3
        self.intent_head = nn.Sequential(
            nn.LayerNorm(feat_size + n_shortcut),
            nn.Linear(feat_size + n_shortcut, hs),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hs, 1),
        )
        self.traj_head = nn.Sequential(
            nn.LayerNorm(feat_size),
            nn.Linear(feat_size, hs),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hs, 16),
        )

    def _cv_prior(self, x):
        cx = x[:, -1, 0]
        cy = x[:, -1, 1]
        w  = x[:, -1, 2]
        h  = x[:, -1, 3]
        vx = x[:, -4:, 4].mean(1)
        vy = x[:, -4:, 5].mean(1)
        hf = self.horizon_frames
        dx = vx.unsqueeze(1) * hf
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
        feats = torch.cat([out, h_cos, h_sin], dim=-1)

        delta = self.traj_head(feats).view(B, 4, 4)
        traj  = self._cv_prior(x) + delta

        if self.n_shortcut > 0:
            ar      = x[:, -1, 3] / (x[:, -1, 2] + 1e-6)
            vx_std  = x[:, :, 4].std(1)
            vy_std  = x[:, :, 5].std(1)
            vx_mean = x[:, -8:, 4].mean(1)
            vy_mean = x[:, -8:, 5].mean(1)
            cx_last = x[:, -1, 0]
            cy_last = x[:, -1, 1]
            speed   = torch.sqrt(vx_mean**2 + vy_mean**2)
            cx_disp = x[:, -1, 0] - x[:, 0, 0]
            cy_disp = x[:, -1, 1] - x[:, 0, 1]
            accel_x = x[:, -4:, 6].mean(1)
            accel_y = x[:, -4:, 7].mean(1)
            ego_spd = x[:, -1, 8]
            w_last  = x[:, -1, 2]
            shortcut = torch.stack([cx_last, cy_last, ar, vx_mean, vy_mean, vx_std, vy_std,
                                    speed, cx_disp, cy_disp, accel_x, accel_y, ego_spd, w_last], dim=1)
            intent_input = torch.cat([feats, shortcut[:, :self.n_shortcut]], dim=-1)
        else:
            intent_input = feats

        return self.intent_head(intent_input).squeeze(-1), traj


class IntentLSTM(nn.Module):
    """LSTM intent classifier: (16, 10) sequence + 20 engineered features -> logit."""
    def __init__(self, seq_input=10, eng_input=20, hidden=128, n_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(seq_input, hidden, n_layers, batch_first=True,
                            dropout=0.3 if n_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden + eng_input),
            nn.Linear(hidden + eng_input, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x_seq, x_eng):
        _, (h, _) = self.lstm(x_seq)
        z = torch.cat([h[-1], x_eng], dim=-1)
        return self.head(z).squeeze(-1)


def _infer_n_shortcut(state_dict, hidden_size):
    n_bands = len(CLOCK_SPEEDS)
    hs = hidden_size + (n_bands - hidden_size % n_bands) % n_bands
    feat_size = hs * 3
    saved_size = state_dict["intent_head.0.weight"].shape[0]
    return max(0, saved_size - feat_size)


def _load_model():
    global _cached_model
    if _cached_model is None:
        with open(MODEL_PATH, "rb") as f:
            ckpt = pickle.load(f)
        if isinstance(ckpt, dict) and ckpt.get("type") == "hybrid_helix":
            hidden_size = ckpt["helix_hidden_size"]
            num_layers  = ckpt.get("helix_num_layers", 2)
            n_shortcut  = _infer_n_shortcut(ckpt["helix_state_dict"], hidden_size)
            m = HelixCrossing(hidden_size=hidden_size, num_layers=num_layers, n_shortcut=n_shortcut)
            m.load_state_dict(ckpt["helix_state_dict"])
            m.eval()
            _cached_model = ("hybrid", m, ckpt["intent_model"])
        elif isinstance(ckpt, dict) and ckpt.get("type") == "helix_crossing":
            hidden_size = ckpt["hidden_size"]
            num_layers  = ckpt.get("num_layers", 2)
            n_shortcut  = _infer_n_shortcut(ckpt["state_dict"], hidden_size)
            m = HelixCrossing(hidden_size=hidden_size, num_layers=num_layers, n_shortcut=n_shortcut)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            _cached_model = ("helix", m, None)
        elif isinstance(ckpt, dict) and ckpt.get("type") == "lstm_xgb":
            hidden   = ckpt.get("intent_hidden", 128)
            n_layers = ckpt.get("intent_layers", 2)
            m = IntentLSTM(hidden=hidden, n_layers=n_layers)
            m.load_state_dict(ckpt["intent_state_dict"])
            m.eval()
            _cached_model = ("lstm_xgb", ckpt, m)
        elif isinstance(ckpt, dict) and "traj" in ckpt:
            _cached_model = ("xgb_traj", ckpt, None)
        else:
            _cached_model = ("xgb", ckpt, None)
    return _cached_model


def _make_features(request: dict) -> np.ndarray:
    bh = np.stack([np.asarray(b, dtype=np.float32) for b in request["bbox_history"]])  # (16, 4)
    cx = (bh[:, 0] + bh[:, 2]) * 0.5 / FW
    cy = (bh[:, 1] + bh[:, 3]) * 0.5 / FH
    w  = (bh[:, 2] - bh[:, 0]) / FW
    h  = (bh[:, 3] - bh[:, 1]) / FH
    vx = np.concatenate([[0.0], np.diff(cx)]).astype(np.float32)
    vy = np.concatenate([[0.0], np.diff(cy)]).astype(np.float32)
    ax = np.concatenate([[0.0, 0.0], np.diff(vx)[1:]]).astype(np.float32)
    ay = np.concatenate([[0.0, 0.0], np.diff(vy)[1:]]).astype(np.float32)
    es = np.asarray(request["ego_speed_history"], dtype=np.float32) / 30.0
    ey = np.asarray(request["ego_yaw_history"],   dtype=np.float32) / 2.0
    return np.stack([cx, cy, w, h, vx, vy, ax, ay, es, ey], axis=1)


def _as_2d(x) -> np.ndarray:
    return np.stack([np.asarray(r, dtype=np.float64) for r in x])


def _engineered_features(req: dict) -> np.ndarray:
    hist = _as_2d(req["bbox_history"])
    cx = (hist[:, 0] + hist[:, 2]) * 0.5
    cy = (hist[:, 1] + hist[:, 3]) * 0.5
    w  = hist[:, 2] - hist[:, 0]
    h  = hist[:, 3] - hist[:, 1]
    vx = np.diff(cx)
    vy = np.diff(cy)
    ego_s = np.asarray(req["ego_speed_history"], dtype=np.float64)
    ego_y = np.asarray(req["ego_yaw_history"],   dtype=np.float64)
    fw = float(req["frame_w"])
    fh = float(req["frame_h"])
    feats = [
        cx[-1] / fw, cy[-1] / fh, w[-1] / fw, h[-1] / fh,
        vx[-4:].mean() / fw, vy[-4:].mean() / fh,
        vx.std() / fw, vy.std() / fh,
        (h / (w + 1e-6)).mean(),
        float(req["ego_available"]),
        ego_s.mean(), ego_s[-1], ego_s.max(),
        ego_y.mean(), ego_y[-1], np.abs(ego_y).max(),
        1.0 if req.get("time_of_day") == "daytime" else 0.0,
        1.0 if req.get("time_of_day") == "nighttime" else 0.0,
        1.0 if req.get("weather") == "rain" else 0.0,
        1.0 if req.get("weather") == "snow" else 0.0,
    ]
    return np.asarray(feats, dtype=np.float32)


def predict(request: dict) -> dict:
    kind, model, xgb_intent = _load_model()

    if kind == "hybrid":
        feats = _make_features(request)
        if not np.isfinite(feats).all():
            feats = np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0)
        x = torch.from_numpy(feats).unsqueeze(0)
        with torch.no_grad():
            _, traj_norm = model(x)

        eng = _engineered_features(request).reshape(1, -1)
        if not np.isfinite(eng).all():
            eng = np.nan_to_num(eng, nan=0.0, posinf=1.0, neginf=-1.0)
        intent = float(np.clip(xgb_intent.predict_proba(eng)[0, 1], 1e-6, 1 - 1e-6))

        fw = float(request["frame_w"])
        fh = float(request["frame_h"])
        scale = np.array([fw, fh, fw, fh], dtype=np.float32)
        traj_px = traj_norm.squeeze(0).numpy() * scale

        out = {"intent": intent}
        for i, key in enumerate(HORIZON_KEYS):
            out[key] = [float(v) if np.isfinite(v) else 0.0 for v in traj_px[i]]
        return out

    if kind == "helix":
        feats = _make_features(request)
        if not np.isfinite(feats).all():
            feats = np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0)
        x = torch.from_numpy(feats).unsqueeze(0)
        with torch.no_grad():
            intent_logit, traj_norm = model(x)
        intent = float(np.clip(torch.sigmoid(intent_logit).item(), 1e-6, 1 - 1e-6))

        fw = float(request["frame_w"])
        fh = float(request["frame_h"])
        scale = np.array([fw, fh, fw, fh], dtype=np.float32)
        traj_px = traj_norm.squeeze(0).numpy() * scale

        out = {"intent": intent}
        for i, key in enumerate(HORIZON_KEYS):
            out[key] = [float(v) if np.isfinite(v) else 0.0 for v in traj_px[i]]
        return out

    if kind == "lstm_xgb":
        seq_feats = _make_features(request)
        if not np.isfinite(seq_feats).all():
            seq_feats = np.nan_to_num(seq_feats, nan=0.0, posinf=1.0, neginf=-1.0)
        eng_feats = _engineered_features(request)
        if not np.isfinite(eng_feats).all():
            eng_feats = np.nan_to_num(eng_feats, nan=0.0, posinf=1.0, neginf=-1.0)

        x_seq = torch.from_numpy(seq_feats).unsqueeze(0)
        x_eng = torch.from_numpy(eng_feats).unsqueeze(0)
        with torch.no_grad():
            intent_prob = float(np.clip(
                torch.sigmoid(xgb_intent(x_seq, x_eng)).item(), 1e-6, 1 - 1e-6))

        seq_flat = seq_feats.ravel().reshape(1, -1)
        hist = np.nan_to_num(_as_2d(request["bbox_history"]), nan=0.0)
        cx = (hist[:, 0] + hist[:, 2]) * 0.5
        cy = (hist[:, 1] + hist[:, 3]) * 0.5
        w_last = hist[-1, 2] - hist[-1, 0]
        h_last = hist[-1, 3] - hist[-1, 1]
        vx_cv = float(np.diff(cx[-5:]).mean())
        vy_cv = float(np.diff(cy[-5:]).mean())
        if not np.isfinite(vx_cv): vx_cv = 0.0
        if not np.isfinite(vy_cv): vy_cv = 0.0
        cur_cx = float(cx[-1]) if np.isfinite(cx[-1]) else 960.0
        cur_cy = float(cy[-1]) if np.isfinite(cy[-1]) else 540.0

        out = {"intent": intent_prob}
        for h_frames, key in zip(HORIZONS_FRAMES, HORIZON_KEYS):
            cv_cx = cur_cx + vx_cv * h_frames
            cv_cy = cur_cy + vy_cv * h_frames
            res_pos = model["traj"]["crossing"][key].predict(seq_flat)[0]
            res_neg = model["traj"]["not_crossing"][key].predict(seq_flat)[0]
            res = intent_prob * res_pos + (1 - intent_prob) * res_neg
            nx = cv_cx + (float(res[0]) if np.isfinite(res[0]) else 0.0)
            ny = cv_cy + (float(res[1]) if np.isfinite(res[1]) else 0.0)
            out[key] = [nx - w_last/2, ny - h_last/2, nx + w_last/2, ny + h_last/2]
        return out

    if kind == "xgb_traj":
        seq = _make_features(request).ravel().reshape(1, -1)
        if not np.isfinite(seq).all():
            seq = np.nan_to_num(seq, nan=0.0, posinf=1.0, neginf=-1.0)

        # intent: conditioned model uses seq(160) + engineered(20) = 180-d; legacy uses 20-d
        is_conditioned = model.get("model_type") == "conditioned"
        if is_conditioned:
            eng = _engineered_features(request).reshape(1, -1)
            if not np.isfinite(eng).all():
                eng = np.nan_to_num(eng, nan=0.0, posinf=1.0, neginf=-1.0)
            intent_feats = np.concatenate([seq, eng], axis=1)
        else:
            intent_feats = _engineered_features(request).reshape(1, -1)
            if not np.isfinite(intent_feats).all():
                intent_feats = np.nan_to_num(intent_feats, nan=0.0, posinf=1.0, neginf=-1.0)
        intent_prob = float(np.clip(model["intent"].predict_proba(intent_feats)[0, 1], 1e-6, 1 - 1e-6))

        hist = np.nan_to_num(_as_2d(request["bbox_history"]), nan=0.0)
        cx = (hist[:, 0] + hist[:, 2]) * 0.5
        cy = (hist[:, 1] + hist[:, 3]) * 0.5
        w_last = hist[-1, 2] - hist[-1, 0]
        h_last = hist[-1, 3] - hist[-1, 1]
        vx_cv = float(np.diff(cx[-5:]).mean())
        vy_cv = float(np.diff(cy[-5:]).mean())
        if not np.isfinite(vx_cv): vx_cv = 0.0
        if not np.isfinite(vy_cv): vy_cv = 0.0
        cur_cx = float(cx[-1]) if np.isfinite(cx[-1]) else 960.0
        cur_cy = float(cy[-1]) if np.isfinite(cy[-1]) else 540.0
        out = {"intent": intent_prob}
        for h_frames, key in zip(HORIZONS_FRAMES, HORIZON_KEYS):
            cv_cx = cur_cx + vx_cv * h_frames
            cv_cy = cur_cy + vy_cv * h_frames
            if is_conditioned:
                res_pos = model["traj"]["crossing"][key].predict(seq)[0]
                res_neg = model["traj"]["not_crossing"][key].predict(seq)[0]
                res = intent_prob * res_pos + (1 - intent_prob) * res_neg
            else:
                res = model["traj"][key].predict(seq)[0]
            nx = cv_cx + (float(res[0]) if np.isfinite(res[0]) else 0.0)
            ny = cv_cy + (float(res[1]) if np.isfinite(res[1]) else 0.0)
            out[key] = [nx - w_last/2, ny - h_last/2, nx + w_last/2, ny + h_last/2]
        return out

    # fallback: original XGBoost baseline (CV trajectory)
    feats = _engineered_features(request).reshape(1, -1)
    if not np.isfinite(feats).all():
        feats = np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0)
    intent_prob = float(model["intent"].predict_proba(feats)[0, 1])
    if not np.isfinite(intent_prob):
        intent_prob = 0.5

    hist = _as_2d(request["bbox_history"])
    cx = (hist[:, 0] + hist[:, 2]) * 0.5
    cy = (hist[:, 1] + hist[:, 3]) * 0.5
    w_last = hist[-1, 2] - hist[-1, 0]
    h_last = hist[-1, 3] - hist[-1, 1]
    vx = float(np.diff(cx[-5:]).mean())
    vy = float(np.diff(cy[-5:]).mean())
    cur_cx, cur_cy = float(cx[-1]), float(cy[-1])
    out = {"intent": intent_prob}
    for h, key in zip(HORIZONS_FRAMES, HORIZON_KEYS):
        nx, ny = cur_cx + vx * h, cur_cy + vy * h
        out[key] = [float(v) if np.isfinite(v) else 0.0
                    for v in [nx - w_last/2, ny - h_last/2, nx + w_last/2, ny + h_last/2]]
    return out
