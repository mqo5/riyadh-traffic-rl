"""Evaluate the simulated camera against ground truth.

ObservationRecorder is a SimHook: it runs a SimObservationSource next to any controller and logs,
per observation and lane, the noisy observation, the camera-rule truth and the injected incidents.

Metrics (definitions):
  availability        share of lane-observations that are valid
  count_mae / bias    |observed - true| vehicles in zone (valid rows)
  queue_mae / bias    same for stopped vehicles
  speed_mae           mean speed error (rows where both exist)
  flow_in/out_wape    15-min, per-approach: sum|obs - true| / sum(true)
  flag precision/recall (noise only)   reported flag vs the camera rule on true data
  incident detection  a lane incident (stalled/closure) counts as detected if its lane reports
                      lane_blocked or stopped_vehicle while it is active; delay = first report - effective start
  false_alarm_per_lane_h  rising flag edges on lanes with no active lane incident, per lane-hour
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import ExperimentCfg
from src.demand.incidents import IncidentInjector
from src.env.network import NetworkInfo
from src.observation.noise import save_conditions
from src.observation.sim_source import SimObservationSource

OBS_FILE = "observations.csv.gz"


class ObservationRecorder:
    """Attach the simulated camera to a run and record observation vs truth."""

    def __init__(self, cfg: ExperimentCfg):
        assert cfg.observation is not None, "experiment config needs an `observation` entry"
        self.cfg = cfg
        self.source: SimObservationSource | None = None
        self.injector: IncidentInjector | None = None
        self.rows: list[tuple] = []

    def on_start(self, traci, t, info, net: NetworkInfo, injector: IncidentInjector | None) -> None:
        self.source = SimObservationSource(self.cfg.observation, self.cfg.intersection, net, traci,
                                           info, self.cfg.seed)
        self.injector = injector

    def on_step(self, t: float) -> None:
        src = self.source
        src.on_sim_step(t)
        if int(round(t)) % self.cfg.observation.camera.interval_s:
            return
        obs = src.observe(t)
        truth = src.last_truth
        if truth is None:
            return
        active = self.injector.active(obs.time_s) if self.injector else []
        lane_inc = {(c.approach, c.lane): c for c in active if c.lane is not None}
        surge = {c.approach for c in active if c.type == "demand_surge"}
        for lane_id, lo in obs.lanes.items():
            tr = truth[lane_id]
            tobs = tr.perfect()
            inc = lane_inc.get((lo.approach, lo.lane_index))
            self.rows.append((
                obs.time_s, obs.received_s, lane_id, lo.approach, lo.lane_index, lo.valid,
                lo.vehicle_count, lo.queue_length, lo.mean_speed, lo.flow_in, lo.flow_out,
                lo.lane_blocked, lo.stopped_vehicle, round(lo.confidence, 4),
                tobs.vehicle_count, tobs.queue_length, tobs.mean_speed, tobs.flow_in, tobs.flow_out,
                tobs.lane_blocked, tobs.stopped_vehicle, tr.green,
                src.noise.detection_factor(obs.time_s, lo.approach), src.noise.camera_down(obs.time_s, lo.approach),
                inc.type if inc else "", inc.id if inc else "", lo.approach in surge,
            ))

    COLUMNS = [
        "time_s", "received_s", "lane", "approach", "lane_index", "valid",
        "count", "queue", "mean_speed", "flow_in", "flow_out", "blocked", "stopped", "confidence",
        "true_count", "true_queue", "true_mean_speed", "true_flow_in", "true_flow_out",
        "true_blocked", "true_stopped", "green", "detection_factor", "camera_down",
        "incident_type", "incident_id", "surge_on_approach",
    ]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.COLUMNS)

    def on_end(self, out_dir: Path) -> dict:
        df = self.frame()
        df.to_csv(out_dir / OBS_FILE, index=False)
        save_conditions(self.source.conditions, out_dir / "camera_conditions.json")
        incidents = self.injector.incidents if self.injector else []
        eff = self.injector.effective_start if self.injector else {}
        m, inc_df = observation_metrics(df, incidents, eff, self.cfg.observation.camera.zone_length_m)
        inc_df.to_csv(out_dir / "obs_incident_detection.csv", index=False)
        return {f"obs_{k}": v for k, v in m.items()}


def _prf(pred: pd.Series, truth: pd.Series) -> tuple[float, float]:
    """Precision and recall; NaN when undefined (no predictions / no true positives to find).
    Pool counts across days rather than averaging these ratios."""
    tp = int((pred & truth).sum())
    p = tp / int(pred.sum()) if pred.any() else np.nan
    r = tp / int(truth.sum()) if truth.any() else np.nan
    return p, r


def rising_edges(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Rows where a lane's flag switches from False to True."""
    d = df.sort_values(["lane", "time_s"])
    prev = d.groupby("lane")[col].shift(1, fill_value=False)
    return d[d[col] & ~prev]


def observation_metrics(df: pd.DataFrame, incidents, effective_start: dict, zone_m: float) -> tuple[dict, pd.DataFrame]:
    v = df[df["valid"]]
    m: dict[str, float] = {
        "availability": float(df["valid"].mean()),
        "count_mae": float((v["count"] - v["true_count"]).abs().mean()),
        "count_bias": float((v["count"] - v["true_count"]).mean()),
        "queue_mae": float((v["queue"] - v["true_queue"]).abs().mean()),
        "queue_bias": float((v["queue"] - v["true_queue"]).mean()),
        "mean_confidence": float(v["confidence"].mean()),
    }
    sp = v.dropna(subset=["mean_speed", "true_mean_speed"])
    m["speed_mae"] = float((sp["mean_speed"] - sp["true_mean_speed"]).abs().mean()) if len(sp) else np.nan
    deg = v["detection_factor"] < 1
    m["confidence_normal"] = float(v.loc[~deg, "confidence"].mean())
    m["confidence_degraded"] = float(v.loc[deg, "confidence"].mean()) if deg.any() else np.nan

    agg = v.assign(bin=(v["time_s"] // 900).astype(int)).groupby(["approach", "bin"])[
        ["flow_in", "true_flow_in", "flow_out", "true_flow_out"]].sum()
    for f in ("flow_in", "flow_out"):
        m[f"{f}_wape"] = float((agg[f] - agg[f"true_{f}"]).abs().sum() / max(1, agg[f"true_{f}"].sum()))

    for name, col in (("blocked", "blocked"), ("stopped", "stopped")):
        p, r = _prf(v[col].astype(bool), v[f"true_{col}"].astype(bool))
        m[f"{name}_flag_precision_vs_rule"] = p
        m[f"{name}_flag_recall_vs_rule"] = r

    # end-to-end incident detection
    rows = []
    flagged = df[df["blocked"] | df["stopped"]]
    for c in incidents:
        if c.lane is None:
            continue
        start = effective_start.get(c.id)
        hits = flagged[(flagged["approach"] == c.approach) & (flagged["lane_index"] == c.lane)]
        if start is not None:
            hits = hits[(hits["time_s"] >= start) & (hits["time_s"] < c.end_s)]
        first = float(hits["time_s"].min()) if start is not None and len(hits) else np.nan
        visible = c.type == "lane_closure" or (c.distance_from_stopline_m or 0) <= zone_m
        rows.append({"incident_id": c.id, "type": c.type, "approach": c.approach, "lane": c.lane,
                     "distance_m": c.distance_from_stopline_m, "in_camera_zone": visible,
                     "effective_start_s": start, "end_s": c.end_s, "detected": not np.isnan(first),
                     "delay_s": first - start if start is not None and not np.isnan(first) else np.nan})
    inc = pd.DataFrame(rows, columns=["incident_id", "type", "approach", "lane", "distance_m", "in_camera_zone",
                                      "effective_start_s", "end_s", "detected", "delay_s"])
    took_effect = inc.loc[inc["effective_start_s"].notna().to_numpy(dtype=bool)]
    vis = took_effect.loc[took_effect["in_camera_zone"].to_numpy(dtype=bool)]
    m["incidents_in_zone"] = int(len(vis))
    m["incident_recall_in_zone"] = float(vis["detected"].mean()) if len(vis) else np.nan
    m["incident_recall_all"] = float(took_effect["detected"].mean()) if len(took_effect) else np.nan
    m["incident_delay_median_s"] = float(vis["delay_s"].median()) if vis["detected"].astype(bool).any() else np.nan

    lane_hours = float(df.groupby("lane")["time_s"].agg(lambda s: s.max() - s.min()).sum()) / 3600
    no_inc = df["incident_id"] == ""
    for name in ("blocked", "stopped"):
        edges = rising_edges(df[no_inc], name)
        m[f"{name}_false_alarm_per_lane_h"] = float(len(edges) / max(lane_hours, 1e-9))
    return m, inc
