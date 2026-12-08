"""Inflow forecaster: one XGBoost regressor per horizon, shared across approaches.

Naive baselines (for honest comparison, computed from the same inputs):
  last_value   inflow of the last 5 min (camera, corrected), held constant
  yesterday    camera inflow in the same window yesterday
  profile      historical mean of this day type for the target window (train days)
Missing baseline values (camera gap, no yesterday) fall back to the profile.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.common.config import ForecasterCfg
from src.forecast.data import DayData, previous_day
from src.forecast.features import feature_frame, feature_names, issue_minutes, target

BASELINES = ("last_value", "yesterday", "profile")


def day_inputs(days: dict[date, DayData], d: date, calib: float, min_cov: float
               ) -> tuple[np.ndarray, np.ndarray | None]:
    today = days[d].cam_corrected(calib, min_cov)
    prev_dd = previous_day(days, d)
    prev = prev_dd.cam_corrected(calib, min_cov) if prev_dd is not None else None
    return today, prev


def dataset(days: dict[date, DayData], dates: list[date], h: int, cfg: ForecasterCfg, calib: float,
            profiles: dict[str, np.ndarray]) -> pd.DataFrame:
    """Features + target (+ date, label) for all issue minutes of the given days."""
    frames = []
    for d in dates:
        dd = days[d]
        today, prev = day_inputs(days, d, calib, cfg.min_coverage)
        mins = issue_minutes(h, cfg)
        X = feature_frame(today, prev, profiles[dd.info.day_type], dd.info, mins, h, cfg)
        X["y"] = target(dd.truth, mins, h, cfg.window_min)
        X["date"] = d
        X["label"] = dd.info.label
        frames.append(X)
    return pd.concat(frames, ignore_index=True)


def baseline_predictions(X: pd.DataFrame, cfg: ForecasterCfg) -> dict[str, np.ndarray]:
    prof = X["prof_target"].fillna(0.0).to_numpy()
    lv = X[f"lag_{cfg.window_min}"].to_numpy()  # inflow of the last window, held constant
    return {
        "last_value": np.where(np.isnan(lv), prof, lv),
        "yesterday": np.where(X["yday_target"].isna(), prof, X["yday_target"]),
        "profile": prof,
    }


@dataclass
class InflowForecaster:
    cfg: ForecasterCfg
    calib: float
    profiles: dict[str, np.ndarray]
    models: dict[int, xgb.XGBRegressor] = field(default_factory=dict)
    best_iteration: dict[int, int] = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return feature_names(self.cfg)

    def fit(self, train: dict[int, pd.DataFrame], val: dict[int, pd.DataFrame], seed: int) -> None:
        x = self.cfg.xgboost
        for h in self.cfg.horizons_min:
            m = xgb.XGBRegressor(
                n_estimators=x.n_estimators, learning_rate=x.learning_rate, max_depth=x.max_depth,
                subsample=x.subsample, colsample_bytree=x.colsample_bytree, min_child_weight=x.min_child_weight,
                early_stopping_rounds=x.early_stopping_rounds, objective="reg:squarederror",
                random_state=seed, n_jobs=8, tree_method="hist",
            )
            m.fit(train[h][self.features], train[h]["y"],
                  eval_set=[(val[h][self.features], val[h]["y"])], verbose=False)
            self.models[h] = m
            self.best_iteration[h] = int(m.best_iteration)

    def predict(self, X: pd.DataFrame, h: int) -> np.ndarray:
        return np.clip(self.models[h].predict(X[self.features]), 0.0, None)

    # -- persistence
    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        for h, m in self.models.items():
            m.save_model(out / f"xgb_h{h}.json")
        np.savez_compressed(out / "profiles.npz", **self.profiles)
        (out / "meta.json").write_text(json.dumps({
            "calib": self.calib, "horizons": list(self.models), "features": self.features,
            "best_iteration": self.best_iteration, "config": self.cfg.model_dump(),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, out: Path, cfg: ForecasterCfg) -> "InflowForecaster":
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        if meta["features"] != feature_names(cfg):
            raise ValueError("saved model was trained with different features; retrain it")
        z = np.load(out / "profiles.npz")
        f = cls(cfg, meta["calib"], {k: z[k] for k in z.files})
        for h in meta["horizons"]:
            m = xgb.XGBRegressor()
            m.load_model(out / f"xgb_h{h}.json")
            f.models[int(h)] = m
        f.best_iteration = {int(k): v for k, v in meta["best_iteration"].items()}
        return f


def errors(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    e = pred - y
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e**2))), "bias": float(np.mean(e))}
