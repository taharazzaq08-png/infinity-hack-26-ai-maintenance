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


def load_all(data_dir=None) -> dict[str, pd.DataFrame]:
    d = Path(data_dir or config.DATA_DIR)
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
