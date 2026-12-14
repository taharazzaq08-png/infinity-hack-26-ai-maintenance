"""Load the Microsoft Azure Predictive Maintenance CSVs."""
from pathlib import Path

import pandas as pd

from src import config

FILES = {
    "telemetry": "PdM_telemetry.csv",
    "errors": "PdM_errors.csv",
    "maint": "PdM_maint.csv",
    "failures": "PdM_failures.csv",
    "machines": "PdM_machines.csv",
}


def resolve_data_dir(data_dir=None) -> Path:
    """Return data_dir if given, else DATA_DIR, falling back to SNAPSHOT_DIR for cloud deploys."""
    if data_dir is not None:
        return Path(data_dir)
    if all((config.DATA_DIR / f).exists() for f in FILES.values()):
        return config.DATA_DIR
    if all((config.SNAPSHOT_DIR / f).exists() for f in FILES.values()):
        return config.SNAPSHOT_DIR
    return config.DATA_DIR


def load_all(data_dir=None) -> dict[str, pd.DataFrame]:
    d = resolve_data_dir(data_dir)
    missing = [f for f in FILES.values() if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {d}. Download the Azure Predictive Maintenance "
            "dataset from Kaggle (arnabbiswas1/microsoft-azure-predictive-maintenance) "
            "and put the PdM_*.csv files there."
        )
    out = {}
    for key, fname in FILES.items():
        df = pd.read_csv(d / fname)
        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"]).astype("datetime64[ns]")
        out[key] = df
    return out
