"""Repair-history search over past errors, component replacements, failures, and work orders.

Supports queries mentioning a machine (e.g. "Machine 4", "M12") or an error code
("error2"), and searches past work orders saved in SQLite so repair knowledge stays
searchable inside the plant.
"""
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src import config

_MACHINE_RE = re.compile(r"\b(?:machine|m)\s*#?\s*(\d{1,4})\b", re.I)
_ERROR_RE = re.compile(r"\berror\s*([1-5])\b", re.I)
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "has", "have", "how", "i", "in", "is", "it", "machine", "motor", "my", "not", "of",
    "on", "or", "should", "the", "this", "to", "what", "when", "where", "which", "why",
    "with", "hai", "hain", "ho", "raha", "rahi", "ka", "ki", "ke", "mein", "aur", "kya",
}


def _read_csv(path: Path, cols: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"]).astype("datetime64[ns]")
    return df


def _load_orders(db_path: Path) -> list[dict]:
    if not db_path.exists():
        return []
    try:
        with closing(sqlite3.connect(db_path)) as c:
            c.row_factory = sqlite3.Row
            has = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='work_orders'").fetchone()
            if not has:
                return []
            return [dict(r) for r in c.execute("SELECT * FROM work_orders ORDER BY id DESC").fetchall()]
    except sqlite3.Error:
        return []


def extract_machine_id(text: str) -> int | None:
    m = _MACHINE_RE.search(text or "")
    return int(m.group(1)) if m else None


def extract_errors(text: str) -> list[str]:
    seen = []
    for n in _ERROR_RE.findall(text or ""):
        eid = f"error{n}"
        if eid not in seen:
            seen.append(eid)
    return seen


class HistorySearch:
    def __init__(self, data_dir=None, db_path=None):
        if data_dir is not None:
            d = Path(data_dir)
        elif (config.DATA_DIR / "PdM_errors.csv").exists():
            d = config.DATA_DIR
        else:
            d = config.SNAPSHOT_DIR
        self.db_path = Path(db_path or config.WORK_ORDERS_DB)
        self.errors = _read_csv(d / "PdM_errors.csv", ["datetime", "machineID", "errorID"])
        self.maint = _read_csv(d / "PdM_maint.csv", ["datetime", "machineID", "comp"])
        self.failures = _read_csv(d / "PdM_failures.csv", ["datetime", "machineID", "failure"])
        self.machines = _read_csv(d / "PdM_machines.csv", ["machineID", "model", "age"])

    def machine_ids(self) -> list[int]:
        if self.machines.empty:
            return []
        return sorted(int(m) for m in self.machines["machineID"].unique())

    def _after_error(self, error_id: str, machine_id: int | None = None, window_h: int = 48) -> dict:
        """Count components replaced or failed within `window_h` hours after `error_id`."""
        errs = self.errors[self.errors["errorID"] == error_id]
        if machine_id is not None:
            errs = errs[errs["machineID"] == machine_id]
        if errs.empty:
            return {"occurrences": 0, "maint": {}, "failures": {}}

        win = pd.Timedelta(hours=window_h)

        def follow_counts(df: pd.DataFrame, col: str) -> dict[str, int]:
            if df.empty:
                return {}
            sub = df if machine_id is None else df[df["machineID"] == machine_id]
            if sub.empty:
                return {}
            m = errs[["machineID", "datetime"]].merge(sub, on="machineID", suffixes=("_e", "_x"))
            m = m[(m["datetime_x"] >= m["datetime_e"]) & (m["datetime_x"] <= m["datetime_e"] + win)]
            if m.empty:
                return {}
            # Count distinct error timestamps leading to each component
            m = m.drop_duplicates(["machineID", "datetime_e", col])
            return m[col].value_counts().to_dict()

        return {
            "occurrences": len(errs),
            "maint": follow_counts(self.maint, "comp"),
            "failures": follow_counts(self.failures, "failure"),
        }

    def _matching_orders(self, text: str, machine_id: int | None = None, limit: int = 3) -> list[dict]:
        orders = _load_orders(self.db_path)
        if not orders:
            return []
        if machine_id is not None:
            mine = [o for o in orders if int(o["machine_id"]) == machine_id]
            if mine:
                return mine[:limit]
        tokens = {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3 and t not in _STOP}
        if not tokens:
            return []
        scored = []
        for o in orders:
            hay = f"{o.get('problem', '')} {o.get('steps', '')}".lower()
            hits = sum(t in hay for t in tokens)
            if hits:
                scored.append((hits, o["id"], o))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [o for _, _, o in scored[:limit]]

    def lookup(self, question: str, query: str = "", machine_id: int | None = None) -> dict:
        """Return {'machine_id': int|None, 'records': list[str], 'summary': str}."""
        mid = machine_id if machine_id is not None else extract_machine_id(question)
        err_ids = extract_errors(f"{question} {query}")
        records: list[str] = []

        if mid is not None:
            prof = self.machines[self.machines["machineID"] == mid]
            if not prof.empty:
                r = prof.iloc[0]
                records.append(f"Machine {mid} profile: {r['model']}, age {int(r['age'])} years.")

            f_m = self.failures[self.failures["machineID"] == mid].sort_values("datetime", ascending=False)
            if not f_m.empty:
                counts = ", ".join(f"{k} ({v}x)" for k, v in f_m["failure"].value_counts().items())
                recent = ", ".join(f"{row['failure']} on {row['datetime'].strftime('%Y-%m-%d')}"
                                   for _, row in f_m.head(4).iterrows())
                records.append(f"Machine {mid} past failures ({len(f_m)} total): {counts}. Most recent: {recent}.")

            m_m = self.maint[self.maint["machineID"] == mid].sort_values("datetime", ascending=False)
            if not m_m.empty:
                counts = ", ".join(f"{k} ({v}x)" for k, v in m_m["comp"].value_counts().items())
                recent = ", ".join(f"{row['comp']} on {row['datetime'].strftime('%Y-%m-%d')}"
                                   for _, row in m_m.head(4).iterrows())
                records.append(f"Machine {mid} component replacements ({len(m_m)} total): {counts}. Most recent: {recent}.")

            e_m = self.errors[self.errors["machineID"] == mid].sort_values("datetime", ascending=False)
            if not e_m.empty:
                counts = ", ".join(f"{k} ({v}x)" for k, v in e_m["errorID"].value_counts().items())
                recent = ", ".join(f"{row['errorID']} on {row['datetime'].strftime('%Y-%m-%d %H:%M')}"
                                   for _, row in e_m.head(5).iterrows())
                records.append(f"Machine {mid} logged errors ({len(e_m)} total): {counts}. Most recent: {recent}.")

        for eid in err_ids:
            if mid is not None:
                local = self._after_error(eid, machine_id=mid)
                if local["occurrences"]:
                    parts = []
                    if local["maint"]:
                        parts.append("replaced: " + ", ".join(f"{k} ({v}x)" for k, v in local["maint"].items()))
                    if local["failures"]:
                        parts.append("failed: " + ", ".join(f"{k} ({v}x)" for k, v in local["failures"].items()))
                    detail = "; ".join(parts) if parts else "no replacement/failure logged within 48h"
                    records.append(f"Machine {mid} had {eid} {local['occurrences']}x before ({detail}).")
            fleet = self._after_error(eid, machine_id=None)
            if fleet["occurrences"]:
                parts = []
                if fleet["maint"]:
                    parts.append("most commonly replaced within 48h: " +
                                 ", ".join(f"{k} ({v}x)" for k, v in list(fleet["maint"].items())[:3]))
                if fleet["failures"]:
                    parts.append("failures within 48h: " +
                                 ", ".join(f"{k} ({v}x)" for k, v in list(fleet["failures"].items())[:3]))
                detail = "; ".join(parts) if parts else "no component correlation logged"
                records.append(f"Fleet history for {eid} ({fleet['occurrences']} events): {detail}.")

        for o in self._matching_orders(f"{question} {query}", machine_id=mid):
            records.append(
                f"Past work order WO-{int(o['id']):04d} (Machine {o['machine_id']}, {o['status']}, "
                f"{o['created_at'][:10]}): {o['problem'][:180]}"
            )

        summary = "\n".join(f"[Repair History] {rec}" for rec in records)
        return {"machine_id": mid, "records": records, "summary": summary}
