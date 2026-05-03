# Submission: Kolagani Pavan Kalyan

---

## Final score

Dev composite score: **0.7077** (`python grade.py` on dev.parquet, 5 000-sample seed=42)

Intent term: 0.827 | Trajectory term: 0.589 | BCE: 0.2057 | Mean ADE: 29.3 px

---

## Approach

Two XGBoost models sharing the same feature extraction — one for crossing intent, one per horizon for trajectory. The intent classifier uses 20 hand-crafted features (position, velocity statistics, aspect ratio, ego motion, context flags) trained with no class rebalancing so predicted probabilities are calibrated. The trajectory system trains four XGBRegressors — one per horizon (500 ms, 1 000 ms, 1 500 ms, 2 000 ms) — to predict (cx, cy) residuals on top of a constant-velocity prior. Each regressor uses a 160-dimensional input: the full 16-frame normalized sequence of (cx, cy, w, h, vx, vy, ax, ay, ego\_speed, ego\_yaw), giving it the complete trajectory shape rather than just aggregate statistics. At inference, the CV prior is computed from the last five frame velocities, the regressor adds a learned correction, and the output bbox is reconstructed from the corrected center. The 7 % positive-class imbalance is handled by keeping calibrated probabilities (no SMOTE, no pos\_weight) so BCE stays low.

## What didn't work

**Helix recurrent encoder:** Built a custom multi-clock phase-rotation RNN (HelixCrossing) for sequence modeling. After 60 epochs the trajectory term was 0.819 — worse than constant velocity (0.806). The intent term was 2.07, way above XGBoost. The RNN bottlenecks trajectory features through the intent objective, and training on CPU converges too slowly to escape this.

**Hybrid model (XGBoost intent + Helix trajectory):** Plugging XGBoost intent back in and keeping Helix for trajectory gave 0.8375 — still worse than the XGBoost CV baseline (0.8311). Helix's learned residuals were slightly hurting, not helping.

**Adding more intent features:** Extended the engineered feature set from 20 to 33 features (deceleration signal, aspect ratio change, bbox area growth, lateral speed comparison). XGBoost log-loss went from 0.2171 to 0.2198 — the extra noise outweighed any signal.

## Where AI tooling sped things up most

Claude Code was fastest at two things: (1) diagnosing the architecture mismatch between training and inference — the saved model had `intent_head.0.weight` shape [192] but predict.py expected [206], traced immediately by reading the state dict shape and computing `n_shortcut = saved_size - feat_size`; (2) refactoring predict.py to auto-detect model type and infer `n_shortcut` from the checkpoint, which made the codebase robust to further architecture changes without manual syncing. The multi-output XGBoost trajectory idea came from stepping back and asking what trains in seconds rather than hours.

## Next experiments

Train a per-horizon LGBM with early stopping on dev ADE instead of full-dataset log-loss. Add ego-relative pedestrian velocity as a feature (currently using absolute pixel velocity, which conflates camera motion with pedestrian motion). Try an ensemble of the XGBoost trajectory residuals with a learned linear blend across horizons (near horizons should trust the CV prior more, far horizons should trust the regressor more).

## How to reproduce

```bash
# from arena/crossing-challenge-starter/
pip install -r requirements.txt

# 1. train intent + trajectory models
python baseline.py          # writes intent_xgb.pkl

# 2. promote to model.pkl
cp intent_xgb.pkl model.pkl

# 3. verify score and tests
python grade.py
python -m pytest tests/test_predict.py -v

# 4. docker build (requires Docker Desktop running)
docker build -t crossing-challenge .
docker run --rm -v "$(pwd)/data:/app/data" crossing-challenge
```

## External data / pretrained weights

None. Only `data/train.parquet` and `data/dev.parquet` from the challenge kit.

---

*Total time: ~6 hours.*
