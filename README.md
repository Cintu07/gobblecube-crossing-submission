# Crossing Challenge Submission

Author: Kolagani Pavan Kalyan

## Score

Dev composite: 0.7077 (lower is better, baseline 0.74).

```
Score: 0.7077  (intent_term 0.827, traj_term 0.589; BCE 0.2057, ADE 29.3 px)
```

Reproduce with `python grade.py`.

## Approach

Two parts, both XGBoost.

**Intent.** XGBoost classifier on a 180-dimensional feature vector. The vector is the 16-frame normalized sequence flattened to 160 dims, concatenated with 20 hand-crafted features (position, velocity statistics, aspect ratio, ego motion, time of day, weather). Trained without class rebalancing so the predicted probabilities stay calibrated and BCE stays low.

**Trajectory.** Eight XGBRegressors total: one per horizon (500 ms, 1 s, 1.5 s, 2 s) for crossing pedestrians, and one per horizon for not-crossing pedestrians. Each regressor takes the same 160-dimensional flattened sequence as input and predicts the (cx, cy) residual on top of a constant-velocity prior. At inference, the two predicted residuals are blended by the predicted intent probability. The trajectory head can learn that crossing pedestrians move differently than non-crossing ones, instead of averaging both behaviors into one regressor.

## Why this beat the baseline

The baseline uses constant velocity for trajectory and 20 features for intent. That loses two things:

1. Constant velocity has compounding error at the 1.5 s and 2 s horizons. A learned residual on top of CV recovers most of that error.
2. The intent classifier with only 20 features misses the full motion shape. Adding the 16-frame sequence as 160 extra features pushes BCE from about 0.215 down to 0.206.

## What did not work

**Helix recurrent encoder.** Built a custom multi-clock phase-rotation RNN with intent and trajectory heads sharing one encoder. After 60 epochs on CPU the trajectory term was 0.819, worse than constant velocity at 0.806. Intent term was 2.07, much worse than XGBoost. The shared encoder bottlenecks trajectory features through the intent objective, and CPU training was too slow to escape it. Code is in `train_crossing.py` for reference.

**XGBoost intent and Helix trajectory.** Kept XGBoost intent and used Helix for trajectory only. Composite was 0.8375, still worse than the XGBoost baseline at 0.8311. The Helix residuals were slightly hurting rather than helping.

**More intent features.** Extended from 20 to 33 features (deceleration signal, aspect ratio change, bbox area growth, lateral speed comparison). Log-loss went from 0.2171 to 0.2198. Extra noise outweighed the signal.

## What I would try next

1. Train each per-horizon trajectory regressor with early stopping on dev ADE instead of a fixed tree count. Far horizons probably benefit from more trees, near horizons from fewer.
2. Add ego-relative pedestrian velocity as an explicit feature. The current velocity features are absolute pixel deltas, which mix camera motion with pedestrian motion. Subtracting the ego yaw rate effect first should help on turning-vehicle frames.
3. Try a small Transformer encoder (4 layers, 64 dim) on the sequence as the intent backbone, compared to the XGBoost classifier at matched parameter count.

## How to reproduce

```bash
pip install -r requirements.txt
python baseline.py
cp intent_xgb.pkl model.pkl
python grade.py
python -m pytest tests/
docker build -t crossing-challenge .
docker run --rm -v "$(pwd)/data:/work" crossing-challenge /work/dev.parquet /work/preds.csv
```

## Files

```
predict.py          submission entry point
baseline.py         training script (XGBoost intent + intent-conditioned trajectory)
helix.py            Helix encoder used by the abandoned approach, kept for predict.py imports
train_crossing.py   abandoned Helix training run, kept as reference for the failed path
grade.py            local dev grader, unchanged from starter
model.pkl           trained weights
Dockerfile, requirements.txt, tests/
```

## External data and pretrained weights

None. Only `data/train.parquet` and `data/dev.parquet` from the challenge kit.

Total time: about 6 hours.
