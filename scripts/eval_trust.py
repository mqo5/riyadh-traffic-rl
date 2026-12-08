"""Replay recorded camera logs through the live ForecastPipeline and evaluate the trust gate.

Usage: python scripts/eval_trust.py --config configs/phase3.yaml --split val|test
Writes results/phase3/trust/<date>.csv.gz and trust_metrics_<split>.csv, trust_disturbances_<split>.csv

Disturbances (per approach): demand surges, lane closures, stalled vehicles in the camera zone,
and event windows with a multiplier >= 1.5. A disturbance counts as "noticed" when the approach's
trust falls below 0.5 between its start and 5 min after its end.
Quiet minutes: no disturbance on that approach from 15 min before it starts to 30 min after it ends.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.config import load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.forecast.data import OBS_FILE, load_days, previous_day  # noqa: E402
from src.forecast.features import _window_mean  # noqa: E402
from src.forecast.model import InflowForecaster  # noqa: E402
from src.forecast.online import ForecastPipeline  # noqa: E402
from src.observation.replay import ReplayObservationSource  # noqa: E402

LOW_TRUST = 0.5
QUIET_BEFORE_MIN, QUIET_AFTER_MIN = 15, 30


def disturbances(dd, cfg) -> list[dict]:
    zone = cfg.observation.camera.zone_length_m
    out = []
    for c in dd.incidents:
        if c.type == "stalled_vehicle" and (c.distance_from_stopline_m or 0) > zone:
            continue  # invisible to the camera; not expected to move trust
        out.append({"kind": c.type, "approach": c.approach, "start_min": c.start_s / 60, "end_min": c.end_s / 60})
    if dd.info.event is not None:
        for w in dd.info.event.windows:
            for a, mult in w.multipliers.items():
                if mult >= 1.5:
                    out.append({"kind": "event", "approach": a, "start_min": w.start_h * 60, "end_min": w.end_h * 60})
    return out


def replay_day(config: str, d: date) -> pd.DataFrame:
    cfg = load_experiment(config)
    res = cfg.abs_path(cfg.paths.results_dir)
    fcfg = cfg.forecast
    model = InflowForecaster.load(res / "model", fcfg.forecaster)
    phi = json.loads((res / "model" / "trust.json").read_text())["phi"]
    days = load_days(cfg, [d], cache_dir=res / "cache")
    try:  # yesterday's camera counts (a feature); missing for the first day of a range
        days.update(load_days(cfg, [d - timedelta(days=1)], cache_dir=res / "cache"))
    except (FileNotFoundError, ValueError):
        pass
    dd = days[d]
    prev = previous_day(days, d)
    prev_cam = prev.cam_corrected(model.calib, fcfg.forecaster.min_coverage) if prev is not None else None
    approaches = list(cfg.intersection.approaches)
    pipe = ForecastPipeline(model, fcfg.trust, phi, dd.info, approaches, cfg.intersection.in_lanes,
                            cfg.observation.camera.interval_s, prev_cam)
    src = ReplayObservationSource(cfg.abs_path(fcfg.camera_logs_dir) / d.isoformat() / OBS_FILE)
    W = fcfg.forecaster.window_min
    rows = []
    for obs in src:
        st = pipe.observe(obs)
        if st is None:
            continue
        m = st.minute
        true_win = _window_mean(dd.truth, np.array([m - W]), np.array([m]))[0] * 60 if m >= W else None
        for k, a in enumerate(approaches):
            t = st.trust.approaches[a]
            rows.append({
                "minute": m, "approach": a, "trust": t.trust, "target": t.target, "score": t.score, "z": t.z,
                "forecast_vph": t.forecast_vph, "observed_vph": t.observed_vph,
                "true_vph": float(true_win[k]) if true_win is not None else np.nan,
                "anomaly": t.anomaly, "incident_flag": t.incident_flag, "verified": t.verified, "reason": t.reason,
                **{f"fc_h{h}": v for h, v in st.forecasts[a].items()},
            })
    df = pd.DataFrame(rows)
    out = res / "trust"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{d.isoformat()}.csv.gz", index=False)
    return df


def evaluate(cfg, days, logs: dict[date, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    dist_rows, quiet_parts, err_parts = [], [], []
    for d, df in logs.items():
        ds = disturbances(days[d], cfg)
        for x in ds:
            g = df[(df["approach"] == x["approach"]) & (df["minute"] >= x["start_min"]) &
                   (df["minute"] <= x["end_min"] + 5)]
            low = g[g["trust"] < LOW_TRUST]
            dist_rows.append({**x, "date": d, "min_trust": float(g["trust"].min()) if len(g) else np.nan,
                              "noticed": bool(len(low)),
                              "delay_min": float(low["minute"].min() - x["start_min"]) if len(low) else np.nan,
                              "anomaly_raised": bool(g["anomaly"].any())})
        quiet = np.ones(len(df), bool)
        for x in ds:
            quiet &= ~((df["approach"] == x["approach"]) & (df["minute"] >= x["start_min"] - QUIET_BEFORE_MIN)
                       & (df["minute"] <= x["end_min"] + QUIET_AFTER_MIN)).to_numpy()
        quiet_parts.append(df[quiet].assign(date=d))
        err_parts.append(df.assign(date=d))
    dist = pd.DataFrame(dist_rows)
    quiet = pd.concat(quiet_parts)
    allr = pd.concat(err_parts)
    q = quiet.sort_values(["date", "approach", "minute"])
    prev_anom = q.groupby(["date", "approach"])["anomaly"].shift(1, fill_value=False)
    m = {
        "quiet_share_low_trust": float((q["trust"] < LOW_TRUST).mean()),
        "quiet_mean_trust": float(q["trust"].mean()),
        "quiet_anomaly_starts_per_approach_h": float((q["anomaly"] & ~prev_anom).sum() / (len(q) / 60)),
        "verified_share": float(allr["verified"].mean()),
    }
    for kind, g in dist.groupby("kind") if len(dist) else []:
        m[f"{kind}_n"] = int(len(g))
        m[f"{kind}_noticed"] = float(g["noticed"].mean())
        m[f"{kind}_median_delay_min"] = float(g["delay_min"].median())
    # is trust informative? 5-min forecast error (vs truth) by trust bin
    e = allr.dropna(subset=["forecast_vph", "true_vph"])
    e = e.assign(abs_err=(e["forecast_vph"] - e["true_vph"]).abs(),
                 trust_bin=pd.cut(e["trust"], [-0.01, 0.25, 0.5, 0.75, 0.999, 1.0],
                                  labels=["0-0.25", "0.25-0.5", "0.5-0.75", "0.75-1", "1"]))
    for b, g in e.groupby("trust_bin", observed=True):
        m[f"fc5_mae_trust_{b}"] = float(g["abs_err"].mean())
        m[f"share_minutes_trust_{b}"] = float(len(g) / len(e))
    return pd.DataFrame([m]).T.rename(columns={0: "value"}), dist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase3.yaml")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    res = cfg.abs_path(cfg.paths.results_dir)
    dates = select_dates(cfg.demand, args.split)
    with ProcessPoolExecutor(max_workers=args.workers or cfg.run.workers) as ex:
        logs = dict(zip(dates, ex.map(replay_day, [args.config] * len(dates), dates)))
    days = load_days(cfg, dates, cache_dir=res / "cache")
    metrics, dist = evaluate(cfg, days, logs)
    metrics.to_csv(res / f"trust_metrics_{args.split}.csv")
    dist.to_csv(res / f"trust_disturbances_{args.split}.csv", index=False)
    print(metrics.round(3).to_string())


if __name__ == "__main__":
    main()
