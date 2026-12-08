"""Validation of signal timing against the hard safety rules in configs/intersection.yaml.

This is the *static* check of programs (baselines now, RL safety layer reuses it in Phase 4):
- every green >= min green (pedestrian minimum on through / one-road-at-a-time phases)
- flashing green, yellow and all-red durations exactly as configured
- free links (right-turn lanes) may keep a yielding green ('g') in every entry
- worst-case red seen by any movement <= max_red
- no two conflicting (foe) links green in the same phase
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from src.common.config import IntersectionCfg


def check_greens(greens_s: list[float], cfg: IntersectionCfg) -> list[str]:
    errs = []
    for ph, g in zip(cfg.phases, greens_s):
        need = cfg.min_green_for(ph)
        if g + 1e-9 < need:
            errs.append(f"{ph.name}: green {g:.1f}s < minimum {need:.1f}s")
    return errs


def worst_case_red(max_greens_s: list[float], cfg: IntersectionCfg) -> list[float]:
    """Longest red per phase when every OTHER phase runs to its maximum green
    (the phase's own flashing green and amber do not count as red)."""
    t = cfg.timing
    total = sum(max_greens_s) + len(max_greens_s) * t.clearance_s
    return [total - g - t.flash_green_s - t.yellow_s for g in max_greens_s]


def check_max_red(max_greens_s: list[float], cfg: IntersectionCfg) -> list[str]:
    return [
        f"{ph.name}: worst-case red {r:.1f}s > max_red {cfg.timing.max_red_s:.1f}s"
        for ph, r in zip(cfg.phases, worst_case_red(max_greens_s, cfg))
        if r > cfg.timing.max_red_s + 1e-9
    ]


def check_cyclic_program(greens_s: list[float], cfg: IntersectionCfg) -> list[str]:
    """Fixed-time program: greens are both actual and maximum greens."""
    return check_greens(greens_s, cfg) + check_max_red(greens_s, cfg)


def check_actuated(cfg: IntersectionCfg) -> list[str]:
    mins = [cfg.min_green_for(p) for p in cfg.phases]
    maxs = [cfg.max_green_for(p) for p in cfg.phases]
    errs = check_greens(mins, cfg) + check_max_red(maxs, cfg)
    errs += [f"{p.name}: max green < min green" for p, lo, hi in zip(cfg.phases, mins, maxs) if hi < lo]
    return errs


def check_clearance(phase_durations: list[tuple[str, float]], cfg: IntersectionCfg) -> list[str]:
    """phase_durations: (state, duration) of a program with entries per phase: green, flashing
    green (1 s each), yellow, all-red. Checks the fixed durations; all-red may only keep the free
    yielding greens ('g') of right-turn lanes."""
    errs = []
    t = cfg.timing
    F = t.flash_green_s
    K = 1 + F + 2
    for i in range(0, len(phase_durations), K):
        entries = phase_durations[i:i + K]
        p = i // K
        for k, (fs, fd) in enumerate(entries[1:1 + F]):
            if abs(fd - 1.0) > 1e-9 or not set(fs) <= set("Ggr"):
                errs.append(f"phase {p}: flashing green step {k} must be 1s of green, got {fd}s ({fs})")
        (ys, yd), (rs, rd) = entries[1 + F], entries[2 + F]
        if "y" not in ys or abs(yd - t.yellow_s) > 1e-9:
            errs.append(f"phase {p}: yellow must be {t.yellow_s}s, got {yd}s ({ys})")
        if not set(rs) <= {"r", "g"} or "r" not in rs or abs(rd - t.all_red_s) > 1e-9:
            errs.append(f"phase {p}: all-red must be {t.all_red_s}s, got {rd}s ({rs})")
    return errs


def foe_matrix(net_file: Path, tls_id: str) -> list[set[int]]:
    """foes[i] = set of link indices that conflict with link i (from the net's junction requests)."""
    root = ET.parse(net_file).getroot()
    junction = next(j for j in root.iter("junction") if j.get("id") == tls_id)
    reqs = sorted(junction.iter("request"), key=lambda r: int(r.get("index")))
    n = len(reqs)
    foes = []
    for r in reqs:
        bits = r.get("foes")  # rightmost char = link 0
        foes.append({j for j in range(n) if bits[n - 1 - j] == "1"})
    return foes


def check_conflicts(green_states: list[str], foes: list[set[int]], names: list[str]) -> list[str]:
    errs = []
    for name, state in zip(names, green_states):
        on = [i for i, c in enumerate(state) if c in "Gg"]
        for i in on:
            for j in on:
                if j > i and j in foes[i] and state[i] == "G" and state[j] == "G":
                    errs.append(f"{name}: links {i} and {j} are both protected green but conflict")
    return errs
