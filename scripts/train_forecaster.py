"""Train the inflow forecaster (XGBoost per horizon) and compare it with naive baselines.

Train days -> fit; val days -> early stopping + trust-gate residual scale (phi); test days -> report.
Usage: python scripts/train_forecaster.py --config configs/phase3.yaml
Writes results/phase3/model/ (models, profiles, meta, trust.json) and forecast_metrics*.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.config import load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.forecast.data import calibration_factor, load_days  # noqa: E402
from src.forecast.features import _window_mean, build_profiles, issue_minutes  # noqa: E402
from src.forecast.model import BASELINES, InflowForecaster, baseline_predictions, dataset, day_inputs, errors  # noqa: E402
from src.forecast.trust import fit_phi  # noqa: E402


def surge_mask(X: pd.DataFrame, days, h: int, W: int, approaches: list[str]) -> np.ndarray:
    """Rows whose target window overlaps a demand surge on that approach."""
    mask = np.zeros(len(X), dtype=bool)
    t0 = (X["issue_minute"] + h - W).to_numpy() * 60
    t1 = (X["issue_minute"] + h).to_numpy() * 60
    appr = X["approach"].to_numpy().astype(int)
    dates = X["date"].to_numpy()
    for d in np.unique(dates):
        for c in days[d].incidents:
            if c.type != "demand_surge":
                continue
            k = approaches.index(c.approach)
            mask |= (dates == d) & (appr == k) & (t0 < c.end_s) & (t1 > c.start_s)
    return mask


def oracle_rate(cfg, X: pd.DataFrame, h: int, W: int, approaches: list[str]) -> np.ndarray:
    """Unreachable floor: the TRUE underlying rate (rates.csv realized_vph) over the target window.
    Its error is pure Poisson arrival randomness (surges excluded), which no forecaster can predict."""
    out = np.full(len(X), np.nan)
    for d in np.unique(X["date"].to_numpy()):
        r = pd.read_csv(cfg.abs_path(cfg.paths.days_dir) / d.isoformat() / "rates.csv")
        step = int(r["interval_start_s"].iloc[1] - r["interval_start_s"].iloc[0]) // 60
        per_min = np.repeat(r[[f"{a}_realized_vph" for a in approaches]].to_numpy(), step, axis=0)
        sel = (X["date"] == d).to_numpy()
        mins = X.loc[sel, "issue_minute"].to_numpy()
        appr = X.loc[sel, "approach"].to_numpy().astype(int)
        cs = np.vstack([np.zeros((1, len(approaches))), np.cumsum(per_min, axis=0)])
        out[sel] = (cs[mins + h, appr] - cs[mins + h - W, appr]) / W
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase3.yaml")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    fc = cfg.forecast.forecaster
    res = cfg.abs_path(cfg.paths.results_dir)
    res.mkdir(parents=True, exist_ok=True)
    approaches = list(cfg.intersection.approaches)

    split = {s: select_dates(cfg.demand, s) for s in ("train", "val", "test")}
    days = load_days(cfg, sorted(d for v in split.values() for d in v), cache_dir=res / "cache")
    train_days = [days[d] for d in split["train"]]
    calib = calibration_factor(train_days, fc.min_coverage)
    profiles = build_profiles(train_days, calib, fc.min_coverage)
    print(f"camera calibration (camera/true inflow, train days) = {calib:.4f}")

    data = {s: {h: dataset(days, split[s], h, fc, calib, profiles) for h in fc.horizons_min} for s in split}
    model = InflowForecaster(fc, calib, profiles)
    model.fit(data["train"], data["val"], seed=cfg.seed)
    model.save(res / "model")
    print("best iterations:", model.best_iteration)

    rows = []
    for s in ("val", "test"):
        for h in fc.horizons_min:
            X = data[s][h]
            preds = {"xgboost": model.predict(X, h), **baseline_predictions(X, fc),
                     "oracle_rate": oracle_rate(cfg, X, h, fc.window_min, approaches)}
            groups = {"all": np.ones(len(X), bool), "surge_window": surge_mask(X, days, h, fc.window_min, approaches)}
            for lab in sorted(X["label"].unique()):
                groups[lab] = (X["label"] == lab).to_numpy()
            for g, mask in groups.items():
                if not mask.any():
                    continue
                for name, p in preds.items():
                    rows.append({"split": s, "horizon_min": h, "group": g, "method": name, "n": int(mask.sum()),
                                 **errors(X["y"].to_numpy()[mask], p[mask])})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(res / "forecast_metrics.csv", index=False)

    # residual scale for the trust gate: 5-min forecasts vs camera on val days (out of sample)
    W = fc.window_min
    Xv = data["val"][W]
    fcv = model.predict(Xv, W)
    obs = np.empty(len(Xv))
    for d in split["val"]:
        today, _ = day_inputs(days, d, calib, fc.min_coverage)
        mins = issue_minutes(W, fc)
        win = _window_mean(today, mins, mins + W) * 60          # camera over the target window
        sel = (Xv["date"] == d).to_numpy()
        obs[sel] = np.concatenate([win[:, a] for a in range(len(approaches))])
    phi = fit_phi(fcv, obs, cfg.forecast.trust.min_scale_vph)
    (res / "model" / "trust.json").write_text(json.dumps({"phi": phi}, indent=2), encoding="utf-8")
    print(f"trust residual scale phi = {phi:.3f}")

    imp = pd.DataFrame({h: pd.Series(model.models[h].feature_importances_, index=model.features)
                        for h in fc.horizons_min})
    imp.sort_values(fc.horizons_min[0], ascending=False).to_csv(res / "feature_importance.csv")

    t = metrics[(metrics["split"] == "test") & (metrics["group"] == "all")]
    print("\nTEST, all days (veh/h per approach):")
    print(t.pivot(index="method", columns="horizon_min", values="mae").round(1).rename(
        columns=lambda h: f"MAE h={h}").join(
        t.pivot(index="method", columns="horizon_min", values="rmse").round(1).rename(
            columns=lambda h: f"RMSE h={h}")).reindex(["xgboost", *BASELINES, "oracle_rate"]).to_string())


if __name__ == "__main__":
    main()
