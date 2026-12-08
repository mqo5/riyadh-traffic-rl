"""ReplayObservationSource: re-delivers a recorded camera log (observations.csv.gz).

Used to drive the forecaster + trust gate offline exactly as live (Phase 3), and later by the
dashboard's REPLAY mode. Only the observation fields are replayed, never the truth columns.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from src.observation.base import IntersectionObservation, LaneObservation, ObservationSource

_COLS = ["time_s", "received_s", "lane", "approach", "lane_index", "valid", "count", "queue", "mean_speed",
         "flow_in", "flow_out", "blocked", "stopped", "confidence"]


def _opt_int(v) -> int | None:
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)


def _opt_float(v) -> float | None:
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


class ReplayObservationSource(ObservationSource):
    name = "replay"

    def __init__(self, obs_csv: Path):
        df = pd.read_csv(obs_csv, usecols=_COLS)
        df = df.sort_values(["time_s", "lane"])
        self._lanes = sorted(df["lane"].unique().tolist(), key=lambda s: (s.split("_")[0], s))
        self._frames: list[IntersectionObservation] = []
        for t, g in df.groupby("time_s", sort=True):
            lanes = {}
            for r in g.itertuples(index=False):
                if r.valid:
                    lo = LaneObservation(r.lane, r.approach, int(r.lane_index), True, _opt_int(r.count),
                                         _opt_int(r.queue), _opt_float(r.mean_speed), _opt_int(r.flow_in),
                                         _opt_int(r.flow_out), bool(r.blocked), bool(r.stopped), float(r.confidence))
                else:
                    lo = LaneObservation.missing(r.lane, r.approach, int(r.lane_index))
                lanes[r.lane] = lo
            self._frames.append(IntersectionObservation(float(t), float(g["received_s"].iloc[0]), self.name, lanes))
        self._times = np.array([f.received_s for f in self._frames])

    def lane_ids(self) -> list[str]:
        return list(self._lanes)

    def __iter__(self) -> Iterator[IntersectionObservation]:
        return iter(self._frames)

    def observe(self, t: float) -> IntersectionObservation:
        k = int(np.searchsorted(self._times, t, side="right")) - 1
        if k < 0:
            first = self._frames[0]
            return IntersectionObservation(t, t, self.name, {
                k2: LaneObservation.missing(k2, v.approach, v.lane_index) for k2, v in first.lanes.items()})
        return self._frames[k]
