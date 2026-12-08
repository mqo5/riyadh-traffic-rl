"""Tuned actuated: the safety validator guards every setting, and SUMO really uses the new timing."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.baselines.actuated import ActuatedController, ActuatedTiming, check_timing


def test_timing_safety(exp_cfg):
    inter = exp_cfg.intersection
    assert check_timing(ActuatedTiming(25, 42, 2), inter) == []
    assert check_timing(ActuatedTiming(12, 42, 3), inter)          # below the pedestrian minimum
    assert check_timing(ActuatedTiming(25, 60, 3), inter)          # max red would exceed 180 s
    assert check_timing(ActuatedTiming(30, 25, 3), inter)          # max < min
    with pytest.raises(ValueError):
        ActuatedController(inter, ActuatedTiming(12, 42, 3))
    assert ActuatedController(inter, ActuatedTiming(25, 42, 2)).name == "actuated_min25_max42_gap2"
    assert ActuatedController(inter).name == "actuated"


def test_test_runs_of_old_setting_are_moved_not_reused(tmp_path):
    from scripts.tune_actuated import guard_test_dir
    folder = tmp_path / "normal" / "actuated_tuned"
    old, new = ActuatedTiming(19, 50, 2), ActuatedTiming(19, 50, 1.5)
    guard_test_dir(folder, old)
    (folder / "2026-02-10").mkdir()
    guard_test_dir(folder, old)                       # same setting: kept in place
    assert (folder / "2026-02-10").exists()
    guard_test_dir(folder, new)                       # new best: old runs moved aside
    assert not (folder / "2026-02-10").exists()
    assert (tmp_path / "normal" / f"actuated_tuned__{old.name}" / "2026-02-10").exists()
    assert new.name in (folder / "setting.json").read_text(encoding="utf-8")


@pytest.mark.sumo
def test_retimed_greens_respect_new_minimum(exp_cfg, tmp_path):
    from src.env.runner import SimulationRunner
    t = ActuatedTiming(28, 35, 2)
    r = SimulationRunner(exp_cfg, date(2026, 1, 4), ActuatedController(exp_cfg.intersection, t),
                         use_incidents=False, begin_s=6 * 3600, end_s=6 * 3600 + 1800, out_root=tmp_path).run()
    s = pd.read_csv(r.out_dir / "steps.csv.gz")
    s = s[s.approach == s.approach.iloc[0]]
    g = (s.stage == "green").to_numpy()
    ph = s.phase.to_numpy()
    runs, i = [], 0
    while i < len(s):
        if g[i]:
            j = i
            while j < len(s) and g[j] and ph[j] == ph[i]:
                j += 1
            runs.append((j - i) * 5)
            i = j
        else:
            i += 1
    inner = runs[1:-1]                    # first/last green may be cut by the run window
    assert inner and min(inner) >= 25     # 28 s minimum, sampled every 5 s
    assert max(inner) <= 35 + 5
