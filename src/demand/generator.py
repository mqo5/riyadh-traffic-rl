"""Sample one simulated day: noisy rates -> Poisson vehicles -> SUMO route file.

Per day folder (data/days/<date>/):
  routes.rou.xml   vehicle types, one route per movement, all vehicles sorted by depart
  rates.csv        per interval and approach: expected vph, realized (noisy) vph, sampled count
  meta.json        day type, split, prayer times, event, totals
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import pandas as pd

from src.common.config import DemandCfg, IntersectionCfg
from src.common.movements import TURN_OFFSET, route_edges, route_id
from src.common.seeding import rng_for
from src.demand.calendar import DayInfo, day_info
from src.demand.prayer_times import PrayerTimes
from src.demand.profiles import expected_rates

ROUTES_FILE = "routes.rou.xml"
RATES_FILE = "rates.csv"
META_FILE = "meta.json"
BLOCKER_TYPE = "blocker"
BLOCKER_LENGTH_M = 5.0


@dataclass(frozen=True)
class Vehicle:
    id: str
    depart: float
    route: str
    vtype: str


def ar1_lognormal(rng: np.random.Generator, n: int, sigma: float, phi: float) -> np.ndarray:
    """Mean-one multiplicative noise with AR(1) correlation in log space."""
    x = np.empty(n)
    x[0] = rng.normal(0, sigma)
    innov = sigma * np.sqrt(1 - phi**2)
    for k in range(1, n):
        x[k] = phi * x[k - 1] + rng.normal(0, innov)
    return np.exp(x - sigma**2 / 2)


def sample_vehicles(
    rates_vph: np.ndarray,
    starts_s: np.ndarray,
    interval_s: float,
    approach: str,
    cfg: DemandCfg,
    rng: np.random.Generator,
    id_prefix: str,
    window_s: tuple[float, float] | None = None,
) -> list[Vehicle]:
    """Poisson arrivals per interval (optionally clipped to window_s), split by turn and vehicle type."""
    turns = list(cfg.approaches[approach].turns.items())
    vtypes = list(cfg.vehicle_mix)
    shares = np.array([cfg.vehicle_mix[v].share for v in vtypes])
    out: list[Vehicle] = []
    k = 0
    for rate, t0 in zip(rates_vph, starts_s):
        lo, hi = float(t0), float(t0) + interval_s
        if window_s is not None:
            lo, hi = max(lo, window_s[0]), min(hi, window_s[1])
            if hi <= lo:
                continue
        for turn, ratio in turns:
            n = rng.poisson(rate * ratio * (hi - lo) / 3600.0)
            if n == 0:
                continue
            departs = np.round(rng.uniform(lo, hi, n), 2)
            types = rng.choice(len(vtypes), size=n, p=shares)
            for dep, ti in zip(departs, types):
                out.append(Vehicle(f"{id_prefix}{approach}{turn}_{k}", float(dep), route_id(approach, turn), vtypes[ti]))
                k += 1
    return out


def realize_day(info: DayInfo, cfg: DemandCfg, seed: int) -> tuple[pd.DataFrame, list[Vehicle]]:
    """Expected rates -> noisy rates -> sampled vehicles for one day."""
    rng = rng_for(seed, info.date, "demand")
    exp = expected_rates(info, cfg)
    n = len(exp)
    interval_s = cfg.noise.interval_min * 60
    day_factor = float(np.exp(rng.normal(0, cfg.noise.day_sigma) - cfg.noise.day_sigma**2 / 2))
    table = {"interval_start_s": exp["interval_start_s"]}
    vehicles: list[Vehicle] = []
    for a in cfg.approaches:
        noise = ar1_lognormal(rng, n, cfg.noise.interval_sigma, cfg.noise.interval_ar1)
        realized = exp[a].to_numpy() * day_factor * noise
        vs = sample_vehicles(realized, exp["interval_start_s"].to_numpy(), interval_s, a, cfg, rng, "")
        counts = np.bincount(
            (np.array([v.depart for v in vs]) // interval_s).astype(int), minlength=n
        )[:n]
        table[f"{a}_expected_vph"] = exp[a].round(3)
        table[f"{a}_realized_vph"] = np.round(realized, 3)
        table[f"{a}_count"] = counts
        vehicles.extend(vs)
    vehicles.sort(key=lambda v: (v.depart, v.id))
    return pd.DataFrame(table), vehicles


def vtypes_xml(cfg: DemandCfg) -> list[str]:
    lines = []
    for name, v in cfg.vehicle_mix.items():
        vclass = {"bus": "bus", "van": "delivery"}.get(name, "passenger")
        lines.append(
            f'    <vType id="{name}" vClass="{vclass}" length="{v.length}" accel="{v.accel}" '
            f'decel="{v.decel}" sigma="{v.sigma}" minGap="{v.minGap}"/>'
        )
    lines.append(
        f'    <vType id="{BLOCKER_TYPE}" vClass="authority" length="{BLOCKER_LENGTH_M}" accel="2.6" decel="4.5" '
        f'sigma="0" color="1,0,0"/>'
    )
    return lines


def routes_xml(cfg: DemandCfg, inter: IntersectionCfg, vehicles: list[Vehicle]) -> str:
    lines = ["<routes>"] + vtypes_xml(cfg)
    for a in inter.approaches:
        for turn in TURN_OFFSET:
            if turn == "U" and not inter.u_turn:
                continue
            edges = " ".join(route_edges(inter.approaches, a, turn))
            lines.append(f'    <route id="{route_id(a, turn)}" edges="{edges}"/>')
    for v in vehicles:
        lines.append(
            f'    <vehicle id={quoteattr(v.id)} depart="{v.depart:.2f}" route="{v.route}" '
            f'type="{v.vtype}" departLane="best" departSpeed="max"/>'
        )
    lines.append("</routes>")
    return "\n".join(lines) + "\n"


def _meta(info: DayInfo, n_vehicles: int, rates: pd.DataFrame, cfg: DemandCfg) -> dict:
    return {
        "date": info.date.isoformat(),
        "weekday": info.weekday,
        "day_type": info.day_type,
        "label": info.label,
        "split": info.split,
        "is_ramadan": info.is_ramadan,
        "is_weekend": info.is_weekend,
        "school_day": info.school_day,
        "event": info.event.model_dump(mode="json") if info.event else None,
        "prayers": {k: PrayerTimes.fmt(v) for k, v in info.prayers.as_dict().items()},
        "prayers_h": {k: round(v, 4) for k, v in info.prayers.as_dict().items()},
        "n_vehicles": n_vehicles,
        "vehicles_per_approach": {a: int(rates[f"{a}_count"].sum()) for a in cfg.approaches},
    }


def generate_day(d: date, cfg: DemandCfg, inter: IntersectionCfg, seed: int, out_dir: Path) -> dict:
    """Write routes, rates and meta for one day; return the meta dict."""
    info = day_info(d, cfg)
    rates, vehicles = realize_day(info, cfg, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ROUTES_FILE).write_text(routes_xml(cfg, inter, vehicles), encoding="utf-8")
    rates.to_csv(out_dir / RATES_FILE, index=False)
    meta = _meta(info, len(vehicles), rates, cfg)
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
