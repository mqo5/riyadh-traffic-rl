"""Tracks -> the frozen LaneObservation format (the real-camera counterpart of SimObservationSource).

Per lane of a zone, at each capture frame:
  vehicle_count   tracked vehicles whose ground point is in the lane's part of the zone
  queue_length    of those, vehicles with speed < halt speed (speed over the last 1 s, see tracks.py)
  mean_speed      mean speed of those with a known speed (m/s), None if none
  flow_in         tracks that entered the zone over its far edge in the last interval: first seen in
                  the zone within entry_band_m of the far edge, or seen beyond it before. A new id that
                  appears deep inside the zone (after an id switch) is not a new vehicle.
  flow_out        tracks that crossed the stop line (left the zone over its exit edge) in the last interval
  lane_blocked / stopped_vehicle
                  the Phase 2 camera rules (configs/observation.yaml), counted in GREEN seconds. They need
                  the lane's signal state; without it (UA-DETRAC has none) both flags are False.
  confidence      the pipeline's own estimate: mean detector score of the zone's boxes in the last interval
                  (last value carried over when the zone is empty)
The same code runs on ground-truth tracks, so CV-vs-truth errors compare like with like.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.observation.base import IntersectionObservation, LaneObservation, ObservationSource
from src.vision.geometry import Zone

GreenFn = Callable[[int, float], bool]        # (lane index, time s) -> lane has green


@dataclass(frozen=True)
class ObserverCfg:
    fps: float
    interval_s: float = 5.0             # flow window = camera interval (Phase 2: 5 s)
    halt_speed_mps: float = 0.1
    stopped_vehicle_min_s: float = 20.0
    stopped_min_clear_gap_m: float = 10.0
    blocked_window_s: float = 15.0
    vehicle_length_m: float = 4.5       # assumed leader length for the free-gap test
    exit_margin_m: float = 1.0          # lateral tolerance when crossing the stop line
    entry_band_m: float = 8.0           # a track first seen this close to the far edge has just entered
    default_confidence: float = 0.9


def zone_events(tr: pd.DataFrame, zone: Zone, margin: float, entry_band: float = 8.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entries over the far edge and exits over the stop line (one each per track at most), with their lane."""
    s = tr.sort_values("frame")
    first = s[s.in_zone].groupby("track_id").head(1)
    seen_beyond = set(s[(s.ry > zone.length_m)].track_id)
    beyond_first = s[s.ry > zone.length_m].groupby("track_id").frame.min()
    ok = (first.ry >= zone.length_m - entry_band) | (
        first.track_id.isin(seen_beyond) & (first.frame > first.track_id.map(beyond_first).fillna(np.inf)))
    entries = first[ok][["frame", "track_id", "lane"]].reset_index(drop=True)
    exits = []
    for tid, g in tr.sort_values("frame").groupby("track_id"):
        inz = g.in_zone.to_numpy()
        if not inz.any():
            continue
        k0 = int(np.argmax(inz))
        ry, rx = g.ry.to_numpy(), g.rx.to_numpy()
        after = np.nonzero((np.arange(len(g)) > k0) & (ry < 0) & (rx >= -margin) & (rx <= zone.width_m + margin))[0]
        if len(after):
            k = after[0]
            last_in = np.nonzero(inz[:k])[0]
            lane = int(g.lane.to_numpy()[last_in[-1]]) if len(last_in) else int(g.lane.to_numpy()[k])
            exits.append((int(g.frame.to_numpy()[k]), tid, lane))
    return entries, pd.DataFrame(exits, columns=["frame", "track_id", "lane"])


class FlagRules:
    """lane_blocked / stopped_vehicle per lane, stepped once per second (same rules as sim_truth.py)."""

    def __init__(self, cfg: ObserverCfg, lanes: int):
        self.cfg = cfg
        self.green_cum: list[list[int]] = [[] for _ in range(lanes)]
        self.blocked_green = [0] * lanes
        self.halt_since: dict[int, float] = {}

    def step(self, t: float, lane_green: list[bool], queued: list[bool], crossed: list[bool]) -> None:
        for i, g in enumerate(lane_green):
            cum = self.green_cum[i]
            cum.append((cum[-1] if cum else 0) + int(g))
            if crossed[i] or not queued[i]:
                self.blocked_green[i] = 0
            elif g:
                self.blocked_green[i] += 1

    def green_since(self, lane: int, seconds_ago: float) -> int:
        cum = self.green_cum[lane]
        if not cum:
            return 0
        k = max(0, len(cum) - 1 - int(round(seconds_ago)))
        return cum[-1] - (cum[k - 1] if k > 0 else 0)

    def flags(self, lane: int, vehicles: pd.DataFrame, t: float) -> tuple[bool, bool]:
        c = self.cfg
        blocked = bool((vehicles.halted.any() if len(vehicles) else False) and self.blocked_green[lane] >= c.blocked_window_s)
        stopped = False
        v = vehicles.sort_values("ry")
        prev_ry = None
        for row in v.itertuples():
            gap = row.ry if prev_ry is None else row.ry - prev_ry - c.vehicle_length_m
            if row.halted and gap >= c.stopped_min_clear_gap_m:
                since = self.halt_since.get(row.track_id, t)
                if self.green_since(lane, t - since) >= c.stopped_vehicle_min_s:
                    stopped = True
            prev_ry = row.ry
        return blocked, stopped


def observe_zone(tr: pd.DataFrame, zone: Zone, cfg: ObserverCfg, stride_s: float | None = None,
                 green: GreenFn | None = None) -> pd.DataFrame:
    """Observations of every lane at capture frames every stride_s (default: the interval).

    `tr` must have road coordinates and speeds (tracks.add_road, tracks.add_speed).
    Returns one row per (frame, lane) with the LaneObservation fields plus t_s.
    """
    fps = cfg.fps
    stride = int(round((stride_s or cfg.interval_s) * fps))
    win = int(round(cfg.interval_s * fps))
    tr = tr.copy()
    tr["halted"] = tr.speed < cfg.halt_speed_mps          # NaN speed -> not halted
    entries, exits = zone_events(tr, zone, cfg.exit_margin_m, cfg.entry_band_m)
    f_min, f_max = int(tr.frame.min()), int(tr.frame.max())
    by_frame = {f: g for f, g in tr[tr.in_zone].groupby("frame")}
    rules = FlagRules(cfg, zone.lanes)
    conf = [cfg.default_confidence] * zone.lanes
    rows = []
    sec = int(round(fps))
    ex_frames = exits.groupby("frame").lane.apply(list).to_dict() if len(exits) else {}
    for f in range(f_min, f_max + 1):
        t = (f - f_min) / fps
        if (f - f_min) % sec == 0:                        # flag rules advance once per second
            g = by_frame.get(f)
            queued = [bool(g is not None and (g[g.lane == i].halted.any())) for i in range(zone.lanes)]
            crossed = [False] * zone.lanes
            for ff in range(max(f_min, f - sec + 1), f + 1):
                for ln in ex_frames.get(ff, []):
                    crossed[ln] = True
            lane_green = [bool(green(i, t)) if green else False for i in range(zone.lanes)]
            rules.step(t, lane_green, queued, crossed)
            if g is not None:
                hs = {}
                for r in g[g.halted].itertuples():
                    hs[r.track_id] = rules.halt_since.get(r.track_id, t)
                rules.halt_since = hs
            else:
                rules.halt_since = {}
        if (f - f_min) < win or (f - f_min) % stride:
            continue
        g = by_frame.get(f, tr.iloc[0:0])
        lo = f - win
        recent = tr[(tr.frame > lo) & (tr.frame <= f) & tr.in_zone]
        for i in range(zone.lanes):
            v = g[g.lane == i]
            rc = recent[recent.lane == i]
            if len(rc):
                conf[i] = float(np.clip(rc.conf.mean(), 0, 1))
            sp = v.speed.dropna()
            blocked, stopped = rules.flags(i, v, t) if green else (False, False)
            rows.append({
                "frame": f, "t_s": t, "lane": i, "lane_id": zone.lane_ids()[i], "approach": zone.approach,
                "vehicle_count": int(len(v)), "queue_length": int(v.halted.sum()),
                "mean_speed": float(sp.mean()) if len(sp) else None,
                "flow_in": int(((entries.frame > lo) & (entries.frame <= f) & (entries.lane == i)).sum()),
                "flow_out": int(((exits.frame > lo) & (exits.frame <= f) & (exits.lane == i)).sum()) if len(exits) else 0,
                "lane_blocked": blocked, "stopped_vehicle": stopped, "confidence": conf[i],
            })
    return pd.DataFrame(rows)


def to_lane_observation(r) -> LaneObservation:
    return LaneObservation(r.lane_id, r.approach, int(r.lane), True, int(r.vehicle_count), int(r.queue_length),
                           None if pd.isna(r.mean_speed) else float(r.mean_speed), int(r.flow_in), int(r.flow_out),
                           bool(r.lane_blocked), bool(r.stopped_vehicle), float(r.confidence))


class VideoObservationSource(ObservationSource):
    """Serves precomputed video observations through the frozen ObservationSource interface.

    observe(t) returns the latest capture at or before t - latency_s (like the simulated camera,
    which delivers each observation latency_s late). Before the first capture all lanes are missing.
    """

    name = "video"

    def __init__(self, obs: pd.DataFrame, latency_s: float = 1.0):
        self.obs = obs.sort_values(["t_s", "lane"])
        self.latency = latency_s
        self._lanes = list(dict.fromkeys(self.obs.lane_id))
        self._meta = self.obs.drop_duplicates("lane_id").set_index("lane_id")[["approach", "lane"]]
        self._times = np.array(sorted(self.obs.t_s.unique()))

    def lane_ids(self) -> list[str]:
        return list(self._lanes)

    def observe(self, t: float) -> IntersectionObservation:
        k = np.searchsorted(self._times, t - self.latency, side="right") - 1
        if k < 0:
            lanes = {l: LaneObservation.missing(l, self._meta.loc[l, "approach"], int(self._meta.loc[l, "lane"]))
                     for l in self._lanes}
            return IntersectionObservation(t - self.latency, t, self.name, lanes)
        tc = float(self._times[k])
        rows = self.obs[self.obs.t_s == tc]
        lanes = {r.lane_id: to_lane_observation(r) for r in rows.itertuples()}
        return IntersectionObservation(tc, t, self.name, lanes)
