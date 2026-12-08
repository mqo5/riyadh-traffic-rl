"""Decision log -> flat table (one row per decision) + the logged state matrix.

Only fields that are in the log are used; derived columns are simple unit conversions
(e.g. camera queue in vehicles = logged normalised queue x the state norm from the config).
Both the gzipped evaluation logs and the plain live log (written while a run is going) are read.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LogLayout:
    """What is needed to read a decision log: names and units from the experiment config."""
    approaches: list[str]                 # e.g. [N, E, S, W]
    phase_names: list[str]                # phase index -> name (Riyadh: one road per phase)
    norm_count: float                     # state norm for camera counts/queues (vehicles)
    forecast_trust_min: float             # trust needed for "forecast-driven" mode

    def phase_name(self, p) -> str | None:
        if p is None or (isinstance(p, float) and math.isnan(p)):
            return None
        return self.phase_names[int(p)]


def iter_records(path: Path, start: int = 0) -> tuple[list[dict], int]:
    """Read decision records from `path` (.gz or plain). For plain files, reading starts at byte
    `start` and a partly written last line is left for the next call. Returns (records, next_start)."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()], 0
    recs: list[dict] = []
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read()
    end = data.rfind(b"\n") + 1                 # only complete lines
    for line in data[:end].decode("utf-8").splitlines():
        if line.strip():
            recs.append(json.loads(line))
    return recs, start + end


def lane_approach(lane: str) -> str:
    """'in_N_2' -> 'N'."""
    return lane.split("_")[1]


def p_next(rec: dict) -> float:
    """Agent probability of 'next' (action 1); NaN when the agent did not decide (fallback)."""
    s = rec.get("scores")
    if not s or rec.get("score_kind") != "action_probs":
        return math.nan
    return float(s[1])


def flatten(rec: dict, lay: LogLayout) -> dict:
    """One decision record -> one flat row (logged values, renamed; units converted)."""
    safety = rec.get("safety") or {}
    fc = rec.get("forecast") or {}
    trust = (fc.get("trust") or {})
    st = rec.get("state") or {}
    rw = rec.get("reward") or {}
    req = rec.get("requested")
    row = {
        "t": rec["t"],
        "mode": rec["mode"],
        "fallback_reason": rec.get("fallback_reason"),
        "agent_in_control": bool(rec.get("agent_in_control")),
        "phase": lay.phase_name(rec.get("phase")),
        "stage": rec.get("stage"),
        "time_in_phase": rec.get("time_in_phase"),
        "request": None if req is None else ("next" if req == 1 else "keep"),
        "requested_phase": lay.phase_name(rec.get("requested_phase")),
        "applied_phase": lay.phase_name(safety.get("applied")),
        "switch": bool(safety.get("switch", False)),
        "override": bool(safety.get("override", False)),
        "override_reason": safety.get("reason") if safety.get("override") else None,
        "safety_reason": safety.get("reason"),
        "p_next": p_next(rec),
        "trust_overall": trust.get("overall", math.nan),
        "anomaly": bool(trust.get("anomaly", False)),
        "queue_total": rw.get("queue", math.nan),
        "reward": rw.get("reward", math.nan),
    }
    red = rec.get("red") or {}
    tr_app = trust.get("approaches") or {}
    fcs = fc.get("forecasts") or {}
    mw = rw.get("max_wait") or {}
    for i, a in enumerate(lay.approaches):
        ta = tr_app.get(a) or {}
        f = fcs.get(a) or {}
        row[f"red_{a}"] = red.get(str(i), red.get(i, math.nan))
        row[f"trust_{a}"] = ta.get("trust", math.nan)
        row[f"trust_reason_{a}"] = ta.get("reason")
        row[f"observed_vph_{a}"] = ta.get("observed_vph", math.nan)
        row[f"fc_now_vph_{a}"] = ta.get("forecast_vph", math.nan)
        for h in ("5", "10", "15"):
            row[f"fc{h}_vph_{a}"] = f.get(h, math.nan)
        row[f"max_wait_{a}"] = mw.get(a, math.nan)
        lanes = sorted({k.split(".")[0] for k in st if k.startswith(f"in_{a}_")})
        valid = [ln for ln in lanes if st.get(f"{ln}.valid", 0.0) > 0.5]
        row[f"cam_lanes_{a}"] = len(valid)
        row[f"cam_queue_{a}"] = (sum(st[f"{ln}.queue"] for ln in valid) * lay.norm_count
                                 if valid else math.nan)
        row[f"blocked_{a}"] = any(st.get(f"{ln}.blocked", 0.0) > 0.5 for ln in valid)
        row[f"stopped_{a}"] = any(st.get(f"{ln}.stopped", 0.0) > 0.5 for ln in valid)
        row[f"cam_conf_{a}"] = (min(st[f"{ln}.confidence"] for ln in valid) if valid else math.nan)
    return row


@dataclass
class DecisionTable:
    """Flat decisions + the logged state vectors (rows aligned)."""
    df: pd.DataFrame
    states: np.ndarray                     # (n, d) float32; NaN rows never occur (state always logged)
    names: list[str] = field(default_factory=list)

    def record(self, i: int) -> dict:
        """The logged record of row i (as written; the state comes from the state matrix)."""
        rec = json.loads(self.df["record"].iat[i])
        rec["state"] = {k: float(v) for k, v in zip(self.names, self.states[i])}
        return rec

    def record_index(self, t: float) -> int:
        """Row of the last decision at or before time t (first row if t is earlier)."""
        i = int(np.searchsorted(self.df["t"].to_numpy(), t, side="right")) - 1
        return max(i, 0)


def build_table(records: list[dict], lay: LogLayout) -> DecisionTable:
    rows = []
    for r in records:
        row = flatten(r, lay)
        row["record"] = json.dumps({k: v for k, v in r.items() if k != "state"}, separators=(",", ":"))
        rows.append(row)
    df = pd.DataFrame(rows)
    names = list(records[0]["state"].keys()) if records else []
    states = np.asarray([[r["state"][k] for k in names] for r in records], dtype=np.float32) \
        if records else np.zeros((0, 0), np.float32)
    return DecisionTable(df, states, names)


def load_table(path: Path, lay: LogLayout) -> DecisionTable:
    recs, _ = iter_records(path)
    return build_table(recs, lay)


def save_cache(tab: DecisionTable, base: Path) -> None:
    """Write <base>.parquet + <base>.npz (state matrix and names)."""
    base.parent.mkdir(parents=True, exist_ok=True)
    tab.df.to_parquet(base.with_suffix(".parquet"), index=False, compression="zstd")
    np.savez_compressed(base.with_suffix(".npz"), states=tab.states, names=np.asarray(tab.names))


def load_cache(base: Path) -> DecisionTable | None:
    pq, nz = base.with_suffix(".parquet"), base.with_suffix(".npz")
    if not (pq.exists() and nz.exists()):
        return None
    z = np.load(nz)
    return DecisionTable(pd.read_parquet(pq), z["states"], [str(x) for x in z["names"]])
