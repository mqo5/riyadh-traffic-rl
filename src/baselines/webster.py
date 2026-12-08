"""Webster fixed-time plans per (day type, time-of-day period).

Like a traffic engineer would, plans are designed from the *expected* (historical average)
demand, not from the noisy realization of a particular day. For each period we use the
peak 1-hour rolling mean of expected flow inside the period.

Webster:  C0 = (1.5 L + 5) / (1 - Y),  clamped to [cycle_min, cycle_max]
          effective greens g_i = (C - L) * y_i / Y
HCM lost time per phase: tL = startup_lost + (yellow + all_red) - effective_green_extension
Displayed green G = g + startup_lost - effective_green_extension
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from src.common.config import DemandCfg, IntersectionCfg
from src.demand.calendar import all_dates, day_info
from src.demand.profiles import expected_rates

PLAN_DAY_TYPES = ("weekday", "weekend", "ramadan")


@dataclass(frozen=True)
class Plan:
    day_type: str
    start_h: float
    end_h: float
    greens_s: tuple[int, ...]          # displayed green per phase
    cycle_s: int
    Y: float
    y: tuple[float, ...]
    design_flows_vph: dict[str, float]


def webster_cycle(lost_time_s: float, Y: float, cmin: float, cmax: float) -> float:
    """Webster optimal cycle, clamped. Y >= 1 (oversaturated) returns cmax."""
    if Y >= 0.999:
        return cmax
    return float(min(max((1.5 * lost_time_s + 5.0) / (1.0 - Y), cmin), cmax))


def lost_time_per_phase(cfg: IntersectionCfg) -> float:
    """Flashing green counts as clearance (drivers stop early on it: MDPI 2022 Saudi study)."""
    w, t = cfg.webster, cfg.timing
    return w.startup_lost_s + t.clearance_s - w.effective_green_extension_s


def mean_pcu(demand: DemandCfg) -> float:
    return sum(v.share * v.pcu for v in demand.vehicle_mix.values())


def phase_flow_ratios(cfg: IntersectionCfg, demand: DemandCfg, flows_vph: dict[str, float]) -> list[float]:
    """Critical flow ratio y per phase from approach flows (veh/h)."""
    s = cfg.webster.saturation_flow_vphpl
    pcu = mean_pcu(demand)
    ys = []
    for ph in cfg.phases:
        approaches = sorted({m.split("_")[0] for m in ph.movements})
        best = 0.0
        for a in approaches:
            turns = demand.approaches[a].turns
            if ph.kind == "approach":   # one road at a time: its through lanes and its left lane
                yt = flows_vph[a] * turns["T"] * pcu / (s * (cfg.in_lanes - 1))
                yl = flows_vph[a] * turns["L"] * pcu / (s * cfg.webster.left_saturation_factor)
                best = max(best, yt, yl)
                continue
            if ph.kind == "through":
                q = flows_vph[a] * (turns["T"] + turns.get("R", 0.0)) * pcu
                cap = s * (cfg.in_lanes - 1)
            else:
                q = flows_vph[a] * turns["L"] * pcu
                cap = s * cfg.webster.left_saturation_factor
            best = max(best, q / cap)
        ys.append(best)
    return ys


def design_plan(cfg: IntersectionCfg, demand: DemandCfg, flows_vph: dict[str, float],
                day_type: str, start_h: float, end_h: float) -> Plan:
    """One Webster plan for the given design flows."""
    w, t = cfg.webster, cfg.timing
    y = phase_flow_ratios(cfg, demand, flows_vph)
    Y = sum(y)
    n = len(cfg.phases)
    L = n * lost_time_per_phase(cfg)
    C = webster_cycle(L, Y, w.cycle_min_s, w.cycle_max_s)
    adj = w.startup_lost_s - w.effective_green_extension_s
    greens = []
    for ph, yi in zip(cfg.phases, y):
        g_eff = (C - L) * (yi / Y if Y > 0 else 1.0 / n)
        G = g_eff + adj
        G = max(G, cfg.min_green_for(ph))
        greens.append(int(math.ceil(G)))
    cycle = sum(greens) + n * t.clearance_s
    return Plan(day_type, start_h, end_h, tuple(greens), int(round(cycle)), round(Y, 4),
                tuple(round(v, 4) for v in y), {k: round(v, 1) for k, v in flows_vph.items()})


def _design_flows(rates: pd.DataFrame, approaches: list[str], start_h: float, end_h: float,
                  interval_min: int) -> dict[str, float]:
    """Peak 1-hour rolling mean of expected flow inside [start_h, end_h)."""
    hours = rates["interval_start_s"] / 3600
    win = max(1, 60 // interval_min)
    out = {}
    for a in approaches:
        rolled = rates[a].rolling(win, min_periods=1, center=True).mean()
        mask = (hours >= start_h) & (hours < end_h)
        out[a] = float(rolled[mask].max())
    return out


def average_expected_rates(demand: DemandCfg, day_type: str) -> pd.DataFrame:
    """Mean expected profile over all calendar days of a day type (event days excluded)."""
    frames = []
    for d in all_dates(demand):
        info = day_info(d, demand)
        if info.day_type == day_type and info.event is None:
            frames.append(expected_rates(info, demand).set_index("interval_start_s"))
    if not frames:
        raise ValueError(f"no calendar days of type {day_type}")
    return (sum(frames) / len(frames)).reset_index()


def compute_plans(cfg: IntersectionCfg, demand: DemandCfg, transform=None) -> dict[str, list[Plan]]:
    """All TOD plans: {day_type: [Plan per period]}. transform(rates) -> rates maps the demand model's
    approach flows (e.g. to a different junction's)."""
    plans: dict[str, list[Plan]] = {}
    approaches = list(cfg.approaches)
    for dt in PLAN_DAY_TYPES:
        try:
            rates = average_expected_rates(demand, dt)
        except ValueError:
            continue
        if transform is not None:
            rates = transform(rates)
        periods = cfg.webster.periods["ramadan" if dt == "ramadan" else "regular"]
        plans[dt] = [
            design_plan(cfg, demand, _design_flows(rates, approaches, h0, h1, demand.noise.interval_min), dt, h0, h1)
            for h0, h1 in periods
        ]
    return plans


def plan_for(plans: list[Plan], t_s: float) -> Plan:
    h = (t_s / 3600.0) % 24
    for p in plans:
        if p.start_h <= h < p.end_h:
            return p
    return plans[-1]


def plans_table(plans: dict[str, list[Plan]], phase_names: list[str]) -> pd.DataFrame:
    rows = []
    for dt, ps in plans.items():
        for p in ps:
            row = {"day_type": dt, "start_h": p.start_h, "end_h": p.end_h, "cycle_s": p.cycle_s, "Y": p.Y}
            row.update({f"green_{n}": g for n, g in zip(phase_names, p.greens_s)})
            row.update({f"y_{n}": v for n, v in zip(phase_names, p.y)})
            row.update({f"flow_{a}": v for a, v in p.design_flows_vph.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def worst_red_fixed(plan: Plan, cfg: IntersectionCfg) -> list[float]:
    """Red time seen by each phase's movements in one cycle (all-red counted as red)."""
    t = cfg.timing
    return [plan.cycle_s - g - t.yellow_s for g in plan.greens_s]

