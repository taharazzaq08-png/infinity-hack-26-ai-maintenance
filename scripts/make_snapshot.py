"""Build a lightweight (<1 MB) fleet snapshot in data/snapshot/ for cloud deployment.

Keeps only the last 48 hourly telemetry rows per machine (LOOKBACK_ROWS) plus the
small errors, maintenance, failures, and machines CSVs, so the app boots online
without committing the 76 MB PdM_telemetry.csv file to GitHub.

Usage:  python scripts/make_snapshot.py
"""
import shutil

import pandas as pd

from src import config
from src.model.predict import LOOKBACK_ROWS


def main():
    src_dir = config.DATA_DIR
    out_dir = config.SNAPSHOT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    tel = pd.read_csv(src_dir / "PdM_telemetry.csv")
    tel["_dt"] = pd.to_datetime(tel["datetime"])
    snap_tel = (
        tel.sort_values(["machineID", "_dt"])
        .groupby("machineID", as_index=False)
        .tail(LOOKBACK_ROWS)
        .drop(columns=["_dt"])
    )
    snap_tel.to_csv(out_dir / "PdM_telemetry.csv", index=False)

    for fname in ("PdM_errors.csv", "PdM_maint.csv", "PdM_failures.csv", "PdM_machines.csv"):
        shutil.copy2(src_dir / fname, out_dir / fname)

    total_kb = sum(p.stat().st_size for p in out_dir.glob("*.csv")) / 1024.0
    print(f"Snapshot written to {out_dir} ({total_kb:.1f} KB total, {len(snap_tel)} telemetry rows)")


if __name__ == "__main__":
    main()
