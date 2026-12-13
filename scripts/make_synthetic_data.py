"""Generate SYNTHETIC data in the Azure PdM schema, for smoke-testing only.

This is NOT the competition dataset. Use it to check the pipeline runs end to
end; train the real model on the Kaggle Azure files.

Usage: python scripts/make_synthetic_data.py <out_dir> [n_machines] [days]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
n_m = int(sys.argv[2]) if len(sys.argv) > 2 else 30
days = int(sys.argv[3]) if len(sys.argv) > 3 else 150
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

hours = pd.date_range("2015-01-01", periods=days * 24, freq="h")
tel_parts, err_rows, maint_rows, fail_rows = [], [], [], []
for m in range(1, n_m + 1):
    n = len(hours)
    volt = rng.normal(170, 15, n)
    rotate = rng.normal(446, 52, n)
    pressure = rng.normal(100, 10, n)
    vib = rng.normal(40, 5, n)
    for _ in range(rng.integers(1, 4)):  # failure events with a visible ramp-up
        f = int(rng.integers(24 * 20, n - 5))
        fail_rows.append((hours[f], m, f"comp{rng.integers(1, 5)}"))
        ramp = np.linspace(0, 1, 48)
        lo = max(0, f - 48)
        k = f - lo
        vib[lo:f] += 18 * ramp[-k:]
        pressure[lo:f] -= 15 * ramp[-k:]
        for h in rng.choice(np.arange(lo, f), size=min(k, 5), replace=False):
            err_rows.append((hours[h], m, f"error{rng.integers(1, 6)}"))
    for h in rng.choice(n, size=8, replace=False):  # background errors
        err_rows.append((hours[h], m, f"error{rng.integers(1, 6)}"))
    for h in range(24 * 15, n, 24 * 40):
        maint_rows.append((hours[h], m, f"comp{rng.integers(1, 5)}"))
    tel_parts.append(pd.DataFrame({"datetime": hours, "machineID": m, "volt": volt,
                                   "rotate": rotate, "pressure": pressure, "vibration": vib}))

pd.concat(tel_parts).to_csv(out / "PdM_telemetry.csv", index=False)
pd.DataFrame(err_rows, columns=["datetime", "machineID", "errorID"]).to_csv(out / "PdM_errors.csv", index=False)
pd.DataFrame(maint_rows, columns=["datetime", "machineID", "comp"]).to_csv(out / "PdM_maint.csv", index=False)
pd.DataFrame(fail_rows, columns=["datetime", "machineID", "failure"]).to_csv(out / "PdM_failures.csv", index=False)
pd.DataFrame({"machineID": range(1, n_m + 1),
              "model": [f"model{rng.integers(1, 5)}" for _ in range(n_m)],
              "age": rng.integers(0, 20, n_m)}).to_csv(out / "PdM_machines.csv", index=False)
print(f"Wrote synthetic data for {n_m} machines x {days} days to {out}")
