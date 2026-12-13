"""Event-level evaluation: does the model warn EARLY ENOUGH, and how many false alarms?

Row-level F1 is inflated because each failure creates 24 almost-identical positive
rows. This asks the question a plant manager cares about:
  1. For each real failure in the test period, how many hours BEFORE it did the
     machine first turn red?  (lead time)
  2. How many red alert episodes were false alarms, per machine per month?

Usage:  python -m src.model.evaluate_events
Uses the same held-out test period as train.py and the model-only red threshold.
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from src import config
from src.data.features import FEATURE_COLS, build_features
from src.data.load import load_all

EPISODE_GAP_H = 6  # red rows closer than this belong to one alert episode
HORIZON = np.timedelta64(config.HORIZON_HOURS, "h")


def main():
    meta = json.loads((config.ARTIFACT_DIR / "meta.json").read_text())
    metrics = json.loads((config.ARTIFACT_DIR / "metrics.json").read_text())
    cut = pd.Timestamp(metrics["split_times"]["val_end"])
    thr = meta["threshold_red"]

    d = load_all()
    feats = build_features(d["telemetry"], d["errors"], d["maint"], d["machines"])
    model = xgb.XGBClassifier()
    model.load_model(config.ARTIFACT_DIR / "model.json")

    test = feats[feats["datetime"] >= cut].copy()
    test["p"] = model.predict_proba(test[FEATURE_COLS])[:, 1]
    reds = test[test["p"] >= thr]
    red_times = {m: np.sort(g["datetime"].to_numpy()) for m, g in reds.groupby("machineID")}

    f = d["failures"][["machineID", "datetime"]].copy()
    f["datetime"] = f["datetime"].dt.floor("h")
    f = f.drop_duplicates()
    f = f[f["datetime"] >= cut]

    # 1) lead time per failure: first red within the 24h before the failure
    leads = []
    for _, r in f.iterrows():
        t = red_times.get(r["machineID"], np.array([], dtype="datetime64[ns]"))
        hi = r["datetime"].to_datetime64()
        win = t[(t >= hi - HORIZON) & (t <= hi)]
        leads.append((hi - win.min()) / np.timedelta64(1, "h") if len(win) else np.nan)
    leads = np.array(leads, dtype=float)
    n = len(leads)

    # 2) false-alarm episodes
    fails_by_m = {m: g["datetime"].to_numpy() for m, g in f.groupby("machineID")}
    episodes = false_eps = 0
    for m, t in red_times.items():
        fl = fails_by_m.get(m, np.array([], dtype="datetime64[ns]"))
        start = prev = t[0]
        spans = []
        for x in t[1:]:
            if (x - prev) > np.timedelta64(EPISODE_GAP_H, "h"):
                spans.append((start, prev))
                start = x
            prev = x
        spans.append((start, prev))
        for s, e in spans:
            episodes += 1
            if not ((fl >= s) & (fl <= e + HORIZON)).any():
                false_eps += 1
    months = max(((test["datetime"].max() - cut).days + 1) / 30.0, 1e-9)
    n_machines = test["machineID"].nunique()

    def pct(mask):
        return float(np.nansum(mask) / n) if n else 0.0

    report = {
        "test_failures": n,
        "detected_any_time": pct(~np.isnan(leads)),
        "warned_at_least_1h_before": pct(leads >= 1),
        "warned_at_least_6h_before": pct(leads >= 6),
        "warned_at_least_12h_before": pct(leads >= 12),
        "median_lead_time_hours": float(np.nanmedian(leads)) if (~np.isnan(leads)).any() else None,
        "alert_episodes": episodes,
        "false_alarm_episodes": false_eps,
        "false_alarms_per_machine_per_month": false_eps / (n_machines * months),
    }
    (config.ARTIFACT_DIR / "event_report.json").write_text(json.dumps(report, indent=2))

    print(f"Failures in test period: {n}")
    print(f"  warned at all (within 24h before): {report['detected_any_time']:.1%}")
    print(f"  warned >= 1h before : {report['warned_at_least_1h_before']:.1%}")
    print(f"  warned >= 6h before : {report['warned_at_least_6h_before']:.1%}")
    print(f"  warned >= 12h before: {report['warned_at_least_12h_before']:.1%}")
    print(f"  median lead time    : {report['median_lead_time_hours']} h")
    print(f"Alert episodes: {episodes}, false alarms: {false_eps} "
          f"({report['false_alarms_per_machine_per_month']:.2f} per machine per month)")


if __name__ == "__main__":
    main()
