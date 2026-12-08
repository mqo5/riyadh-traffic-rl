"""Dashboard config (configs/dashboard.yaml)."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from src.common.config import REPO_ROOT


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExplainCfg(_Strict):
    reference_scenario: str
    reference_seed: int
    reference_every: int = Field(ge=1)
    top_groups: int = Field(ge=1)
    min_change: float = Field(ge=0)


class LiveCfg(_Strict):
    out_dir: Path
    scenario: str
    model: str
    day: str
    begin: str
    end: str
    speed: float = Field(gt=0)
    gui: bool
    refresh_s: float = Field(gt=0)


class DashboardCfg(_Strict):
    seed: int
    phase5_dir: Path
    cache_dir: Path
    scenarios: dict[str, Path]
    explain: ExplainCfg
    live: LiveCfg

    def abs(self, p: Path) -> Path:
        return p if p.is_absolute() else REPO_ROOT / p


def load_dashboard(path: str | Path) -> DashboardCfg:
    p = Path(path)
    p = p if p.is_absolute() else REPO_ROOT / p
    with open(p, encoding="utf-8") as f:
        cfg = DashboardCfg.model_validate(yaml.safe_load(f))
    if cfg.explain.reference_scenario not in cfg.scenarios or cfg.live.scenario not in cfg.scenarios:
        raise ValueError("explain.reference_scenario and live.scenario must be listed under scenarios")
    return cfg


def hhmm(s: str) -> int:
    """'17:30' -> seconds of the day."""
    h, m = s.split(":")
    return int(h) * 3600 + int(m) * 60
