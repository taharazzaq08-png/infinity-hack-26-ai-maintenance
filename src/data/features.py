"""Feature engineering + label creation for the Azure PdM dataset.

Everything here works on any subset of machines, so the same code scores the
whole fleet at training time and a single new sensor row at demo time.
"""
import numpy as np
import pandas as pd

from src.config import ERROR_IDS, SENSORS

WINDOWS = (3, 24)

FEATURE_COLS = (
    list(SENSORS)
    + [f"{s}_mean_{w}h" for s in SENSORS for w in WINDOWS]
    + [f"{s}_std_{w}h" for s in SENSORS for w in WINDOWS]
    + [f"{e}_24h" for e in ERROR_IDS]
    + ["errors_total_24h", "hours_since_maint", "age"]
)


def build_features(tel, errors, maint, machines) -> pd.DataFrame:
    """One feature row per (machineID, datetime) hourly telemetry row."""
    tel = tel.sort_values(["machineID", "datetime"]).reset_index(drop=True)
    feats = tel[["machineID", "datetime"] + SENSORS].copy()
    g = tel.groupby("machineID")

    # Rolling sensor statistics (past-only windows, no leakage).
    for s in SENSORS:
        for w in WINDOWS:
            r = g[s].rolling(w, min_periods=1)
            feats[f"{s}_mean_{w}h"] = r.mean().reset_index(level=0, drop=True)
            feats[f"{s}_std_{w}h"] = r.std().reset_index(level=0, drop=True).fillna(0.0)

    # Error counts in the last 24 hours, per error type.
    e = errors.copy()
    if len(e):
        e["datetime"] = e["datetime"].dt.floor("h").astype("datetime64[ns]")
        e["n"] = 1
        cnt = (
            e.pivot_table(index=["machineID", "datetime"], columns="errorID",
                          values="n", aggfunc="sum", fill_value=0)
            .reindex(columns=ERROR_IDS, fill_value=0)
            .reset_index()
        )
        feats = feats.merge(cnt, on=["machineID", "datetime"], how="left")
    for c in ERROR_IDS:
        if c not in feats:
            feats[c] = 0
        feats[c] = feats[c].fillna(0)
    ge = feats.groupby("machineID")
    for c in ERROR_IDS:
        feats[f"{c}_24h"] = ge[c].rolling(24, min_periods=1).sum().reset_index(level=0, drop=True)
    feats["errors_total_24h"] = feats[[f"{c}_24h" for c in ERROR_IDS]].sum(axis=1)
    feats = feats.drop(columns=ERROR_IDS)

    # Hours since the last maintenance event (any component).
    m = maint[["machineID", "datetime"]].rename(columns={"datetime": "mt"}).copy()
    m["mt"] = m["mt"].astype("datetime64[ns]")
    m = m.sort_values("mt")
    feats = feats.sort_values("datetime")
    feats = pd.merge_asof(feats, m, left_on="datetime", right_on="mt",
                          by="machineID", direction="backward")
    feats["hours_since_maint"] = (
        (feats["datetime"] - feats["mt"]).dt.total_seconds() / 3600.0
    ).fillna(8760.0)
    feats = feats.drop(columns=["mt"])

    # Machine age.
    feats = feats.merge(machines[["machineID", "age"]], on="machineID", how="left")
    feats["age"] = feats["age"].fillna(machines["age"].median() if len(machines) else 0)

    feats = feats.sort_values(["machineID", "datetime"]).reset_index(drop=True)
    return feats


def make_labels(feats: pd.DataFrame, failures: pd.DataFrame, horizon: int = 24) -> np.ndarray:
    """1 if the machine fails within `horizon` hours after the row's timestamp."""
    f = failures[["machineID", "datetime"]].copy()
    f["datetime"] = f["datetime"].dt.floor("h").astype("datetime64[ns]")
    f = f.drop_duplicates()
    offs = pd.DataFrame({"off": range(horizon)})
    keys = f.merge(offs, how="cross")
    keys["datetime"] = keys["datetime"] - pd.to_timedelta(keys["off"], unit="h")
    keys = keys[["machineID", "datetime"]].drop_duplicates()
    keys["y"] = 1
    out = feats[["machineID", "datetime"]].merge(keys, how="left", on=["machineID", "datetime"])
    return out["y"].fillna(0).astype(int).to_numpy()
