"""Scoring: fleet status + single new sensor readings (what judges will test)."""
import json
import math

import pandas as pd
import xgboost as xgb

from src import config
from src.config import SENSORS
from src.data.features import FEATURE_COLS, build_features
from src.data.load import load_all
from src.model.explain import explain

LOOKBACK_ROWS = 48  # enough history for the 24h windows


class Predictor:
    def __init__(self, data=None):
        mp, jp = config.ARTIFACT_DIR / "model.json", config.ARTIFACT_DIR / "meta.json"
        if not (mp.exists() and jp.exists()):
            raise FileNotFoundError("Model not trained yet. Run: python -m src.model.train")
        self.meta = json.loads(jp.read_text())
        self.model = xgb.XGBClassifier()
        self.model.load_model(mp)
        self.data = data if data is not None else load_all()
        self._latest = None
        self._repaired_at: dict[int, pd.Timestamp] = {}

    # ---- helpers -------------------------------------------------------
    def status(self, p: float) -> str:
        if p >= self.meta["threshold_red"]:
            return "red"
        if p >= self.meta["threshold_yellow"]:
            return "yellow"
        return "green"

    _RANK = {"green": 0, "yellow": 1, "red": 2}

    def anomaly_check(self, vals: dict) -> tuple[str, list[str]]:
        """Point-in-time check of the CURRENT reading against healthy norms.

        The XGBoost model looks at 24h trends, so a sudden single-row spike barely
        moves it. This catches that case: yellow if one sensor is >=3 std devs from
        normal, red if two sensors are, or any sensor is >=5.
        """
        base, std = self.meta["baseline"], self.meta.get("sensor_std", {})
        zs = {s: (float(vals[s]) - base[s]) / std[s] for s in SENSORS if std.get(s)}
        hits = {s: z for s, z in zs.items() if abs(z) >= 3}
        level = "green"
        if hits:
            level = "yellow"
        if len(hits) >= 2 or any(abs(z) >= 5 for z in zs.values()):
            level = "red"
        msgs = [f"{s.capitalize()} reading is {abs(z):.1f} std devs "
                f"{'above' if z > 0 else 'below'} normal ({vals[s]:.1f} vs {base[s]:.1f})"
                for s, z in sorted(hits.items(), key=lambda kv: -abs(kv[1]))]
        return level, msgs

    def _combine(self, model_status: str, anomaly_level: str) -> str:
        return max(model_status, anomaly_level, key=self._RANK.get)

    def machine_ids(self) -> list[int]:
        return sorted(int(m) for m in self.data["machines"]["machineID"].unique())

    def last_reading(self, machine_id: int) -> dict:
        tel = self.data["telemetry"]
        row = tel[tel["machineID"] == machine_id].sort_values("datetime").iloc[-1]
        return {s: float(row[s]) for s in SENSORS}

    def _post_repair_errors(self, err: pd.DataFrame) -> pd.DataFrame:
        if not self._repaired_at or err.empty:
            return err
        keep = pd.Series(True, index=err.index)
        for mid, ts in self._repaired_at.items():
            keep &= ~((err["machineID"] == mid) & (err["datetime"] < ts))
        return err[keep]

    def _subset(self, machine_ids=None):
        tel = self.data["telemetry"]
        if machine_ids is not None:
            tel = tel[tel["machineID"].isin(machine_ids)]
        if self._repaired_at:
            keep = pd.Series(True, index=tel.index)
            for mid, ts in self._repaired_at.items():
                keep &= ~((tel["machineID"] == mid) & (tel["datetime"] < ts))
            tel = tel[keep]
        return (tel.sort_values(["machineID", "datetime"])
                   .groupby("machineID").tail(LOOKBACK_ROWS))

    # ---- fleet ---------------------------------------------------------
    def score_latest(self) -> pd.DataFrame:
        """Risk, status and reasons for every machine at its latest reading."""
        if self._latest is None:
            feats = build_features(self._subset(), self._post_repair_errors(self.data["errors"]),
                                   self.data["maint"], self.data["machines"])
            last = feats.groupby("machineID").tail(1).reset_index(drop=True)
            X = last[FEATURE_COLS]
            p = self.model.predict_proba(X)[:, 1]
            model_reasons = explain(self.model, X, self.meta)
            statuses, reasons = [], []
            for i, v in enumerate(p):
                lvl, msgs = self.anomaly_check(last.iloc[i][SENSORS])
                statuses.append(self._combine(self.status(v), lvl))
                reasons.append(msgs + model_reasons[i])
            self._latest = pd.DataFrame({
                "machineID": last["machineID"], "as_of": last["datetime"],
                "risk": p, "status": statuses, "reasons": reasons,
            }).sort_values("machineID").reset_index(drop=True)
        return self._latest

    # ---- new readings --------------------------------------------------
    def score_reading(self, machine_id: int, reading: dict, errors=None,
                      timestamp=None, persist: bool = False) -> dict:
        """Score one new sensor row for a machine.

        reading: {"volt":..,"rotate":..,"pressure":..,"vibration":..}
        errors:  optional list like ["error1","error3"] seen at this timestamp
        persist: append the row to the machine's history (so later rows chain on it)
        """
        missing = [s for s in SENSORS if reading.get(s) is None or pd.isna(reading.get(s))]
        if missing:
            raise ValueError(f"Missing sensor values: {missing}")
        if pd.isna(machine_id):
            raise ValueError("Missing machineID")
        for s in SENSORS:
            val = float(reading[s])
            if not math.isfinite(val):
                raise ValueError(f"Invalid non-finite value for {s}")
        machine_id = int(machine_id)
        tel = self.data["telemetry"]
        hist = tel[tel["machineID"] == machine_id].sort_values("datetime")
        if hist.empty:
            raise ValueError(f"Unknown machineID {machine_id}")
        ts = (pd.Timestamp(timestamp) if timestamp is not None
              else hist["datetime"].iloc[-1] + pd.Timedelta(hours=1))
        new = pd.DataFrame([{"datetime": ts, "machineID": machine_id,
                             **{s: float(reading[s]) for s in SENSORS}}])
        new["datetime"] = new["datetime"].astype("datetime64[ns]")

        err = self.data["errors"]
        err = err[err["machineID"] == machine_id]
        repaired_ts = self._repaired_at.get(machine_id)
        if repaired_ts is not None and ts >= repaired_ts:
            err = err[err["datetime"] >= repaired_ts]
        if errors:
            add = pd.DataFrame({"datetime": [ts] * len(errors), "machineID": machine_id,
                                "errorID": list(errors)})
            add["datetime"] = add["datetime"].astype("datetime64[ns]")
            err = pd.concat([err, add], ignore_index=True)

        prior = hist[hist["datetime"] < ts]
        if repaired_ts is not None and ts >= repaired_ts:
            prior = prior[prior["datetime"] >= repaired_ts]
        prior = prior.tail(LOOKBACK_ROWS - 1)
        sub = pd.concat([prior, new], ignore_index=True)
        feats = build_features(
            sub, err,
            self.data["maint"][self.data["maint"]["machineID"] == machine_id],
            self.data["machines"][self.data["machines"]["machineID"] == machine_id])
        row = feats[feats["datetime"] == ts].tail(1)
        X = row[FEATURE_COLS]
        p = float(self.model.predict_proba(X)[:, 1][0])

        if persist:
            self.data["telemetry"] = pd.concat([tel, new], ignore_index=True)
            if errors:
                self.data["errors"] = pd.concat([self.data["errors"], add], ignore_index=True)
            self._latest = None
        lvl, anomaly_msgs = self.anomaly_check({s: float(reading[s]) for s in SENSORS})
        return {"machineID": machine_id, "timestamp": ts, "risk": p,
                "status": self._combine(self.status(p), lvl),
                "reasons": anomaly_msgs + explain(self.model, X, self.meta)[0]}

    def score_rows(self, df: pd.DataFrame, persist: bool = True) -> pd.DataFrame:
        """Batch: df needs machineID + the 4 sensors; datetime and errors optional."""
        req = ["machineID", *SENSORS]
        missing_cols = [c for c in req if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        if df.empty:
            raise ValueError("CSV has no data rows to score.")

        known = set(self.machine_ids())
        for idx, r in df.iterrows():
            if pd.isna(r["machineID"]):
                raise ValueError(f"Row {idx + 1}: missing machineID")
            mid = int(r["machineID"])
            if mid not in known:
                raise ValueError(f"Row {idx + 1}: unknown machineID {mid}")
            for s in SENSORS:
                if pd.isna(r[s]) or not math.isfinite(float(r[s])):
                    raise ValueError(f"Row {idx + 1}: invalid value for {s}")
            if "datetime" in df.columns and pd.notna(r["datetime"]):
                pd.Timestamp(r["datetime"])

        out = []
        for _, r in df.iterrows():
            errs = None
            if "errors" in df.columns and isinstance(r["errors"], str) and r["errors"].strip():
                errs = [e.strip() for e in r["errors"].replace(";", ",").split(",") if e.strip()]
            res = self.score_reading(
                int(r["machineID"]), {s: r[s] for s in SENSORS}, errors=errs,
                timestamp=r["datetime"] if "datetime" in df.columns and pd.notna(r["datetime"]) else None,
                persist=persist)
            res["reasons"] = "; ".join(res["reasons"])
            out.append(res)
        return pd.DataFrame(out)

    def mark_repaired(self, machine_id: int, reading: dict | None = None) -> dict:
        """Log maintenance + post-repair check reading so the machine resets to healthy."""
        machine_id = int(machine_id)
        tel = self.data["telemetry"]
        hist = tel[tel["machineID"] == machine_id].sort_values("datetime")
        if hist.empty:
            raise ValueError(f"Unknown machineID {machine_id}")
        ts = hist["datetime"].iloc[-1] + pd.Timedelta(hours=1)
        vals = {s: float(reading[s]) if reading and reading.get(s) is not None else float(self.meta["baseline"][s])
                for s in SENSORS}

        maint_add = pd.DataFrame([{"datetime": ts, "machineID": machine_id, "comp": "repaired"}])
        maint_add["datetime"] = maint_add["datetime"].astype("datetime64[ns]")
        self.data["maint"] = pd.concat([self.data["maint"], maint_add], ignore_index=True)
        self._repaired_at[machine_id] = ts
        return self.score_reading(machine_id, vals, timestamp=ts, persist=True)
