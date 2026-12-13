"""Turn model contributions into short human-readable reasons.

Uses XGBoost's built-in SHAP-style contributions (pred_contribs), so no extra
dependency. "Normal" = the average of healthy training rows.
"""
import numpy as np
import xgboost as xgb

from src.config import SENSORS


def _sentence(f: str, v: float, base: dict) -> str:
    b = base.get(f, 0.0)
    for s in SENSORS:
        name = s.capitalize()
        if f == s:
            pct = (v - b) / b * 100 if b else 0.0
            return f"{name} reading is {pct:+.0f}% vs normal ({v:.1f} vs {b:.1f})"
        if f.startswith(f"{s}_mean_"):
            pct = (v - b) / b * 100 if b else 0.0
            w = f.rsplit("_", 1)[-1]
            return f"{name} averaged over last {w} is {pct:+.0f}% vs normal ({v:.1f} vs {b:.1f})"
        if f.startswith(f"{s}_std_"):
            w = f.rsplit("_", 1)[-1]
            direction = "more" if v > b else "less"
            return f"{name} is fluctuating {direction} than normal over last {w} (std {v:.1f} vs {b:.1f})"
    if f == "errors_total_24h":
        return f"{int(v)} error events logged in the last 24h"
    if f.startswith("error"):
        return f"{f.split('_')[0]} logged {int(v)}x in the last 24h"
    if f == "hours_since_maint":
        return f"{v:.0f} hours since the last maintenance"
    if f == "age":
        return f"Machine age is {v:.0f} years"
    return f"{f} = {v:.2f}"


def explain(model, X, meta: dict, top: int = 3) -> list[list[str]]:
    """Top reasons pushing each row's risk UP. Returns one list of strings per row."""
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    base = meta["baseline"]
    out = []
    for i in range(len(X)):
        msgs = []
        for j in np.argsort(-contrib[i])[:top]:
            if contrib[i][j] > 0:
                msgs.append(_sentence(X.columns[j], float(X.iloc[i, j]), base))
        out.append(msgs)
    return out
