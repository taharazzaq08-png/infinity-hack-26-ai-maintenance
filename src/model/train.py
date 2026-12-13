"""Train the failure-prediction model.

Usage:  python -m src.model.train

Time-based split (70% train / 15% validation / 15% test) so the reported
precision/recall/F1 reflect predicting the *future*, not shuffled leakage.
"""
import json

import numpy as np
import xgboost as xgb
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

from src import config
from src.data.features import FEATURE_COLS, build_features, make_labels
from src.data.load import load_all


def best_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))])


def main():
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    d = load_all()
    print("Building features...")
    feats = build_features(d["telemetry"], d["errors"], d["maint"], d["machines"])
    y = make_labels(feats, d["failures"], config.HORIZON_HOURS)
    X = feats[FEATURE_COLS]

    times = np.sort(feats["datetime"].unique())
    c1, c2 = times[int(len(times) * 0.70)], times[int(len(times) * 0.85)]
    t = feats["datetime"].to_numpy()
    tr, va, te = t < c1, (t >= c1) & (t < c2), t >= c2
    for name, m in (("train", tr), ("val", va), ("test", te)):
        print(f"{name}: {m.sum():>8} rows, {y[m].sum():>6} positive")
    if y[tr].sum() == 0 or y[va].sum() == 0 or y[te].sum() == 0:
        raise SystemExit("A split has no failures - check the data / horizon.")

    spw = min(10.0, (y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()))
    model = xgb.XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
        early_stopping_rounds=30, tree_method="hist", n_jobs=-1, random_state=42,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)

    thr = best_threshold(y[va], model.predict_proba(X[va])[:, 1])
    p_te = model.predict_proba(X[te])[:, 1]
    pred = (p_te >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()

    metrics = {
        "horizon_hours": config.HORIZON_HOURS,
        "threshold_red": thr,
        "threshold_yellow": max(thr * 0.5, 0.02),
        "test": {
            "rows": int(te.sum()), "positives": int(y[te].sum()),
            "precision": float(precision_score(y[te], pred, zero_division=0)),
            "recall": float(recall_score(y[te], pred, zero_division=0)),
            "f1": float(f1_score(y[te], pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y[te], p_te)),
            "avg_precision": float(average_precision_score(y[te], p_te)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "split_times": {"train_end": str(c1), "val_end": str(c2)},
        "feature_importance": sorted(
            zip(FEATURE_COLS, map(float, model.feature_importances_)),
            key=lambda kv: -kv[1])[:15],
    }
    meta = {
        "feature_cols": FEATURE_COLS,
        "baseline": X[tr & (y == 0)].mean().to_dict(),  # "normal" values, used to explain
        "sensor_std": X.loc[tr & (y == 0), config.SENSORS].std().to_dict(),  # for z-scores
        "threshold_red": metrics["threshold_red"],
        "threshold_yellow": metrics["threshold_yellow"],
        "horizon_hours": config.HORIZON_HOURS,
    }
    model.save_model(config.ARTIFACT_DIR / "model.json")
    (config.ARTIFACT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    (config.ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    t_ = metrics["test"]
    print(f"\nTEST  precision={t_['precision']:.3f}  recall={t_['recall']:.3f}  "
          f"F1={t_['f1']:.3f}  ROC-AUC={t_['roc_auc']:.3f}")
    print("Saved model.json, meta.json, metrics.json ->", config.ARTIFACT_DIR)


if __name__ == "__main__":
    main()
