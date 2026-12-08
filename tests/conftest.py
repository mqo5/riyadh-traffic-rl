"""Shared fixtures: configs loaded from configs/ (the same files experiments use)."""
from __future__ import annotations

import os
import shutil

import pytest

import src  # noqa: F401  (fixes SUMO tools path precedence)
from src.common.config import (
    DemandCfg,
    ExperimentCfg,
    IncidentsCfg,
    IntersectionCfg,
    ObservationCfg,
    load_experiment,
)

CONFIG = "configs/phase1.yaml"
CONFIG_PHASE2 = "configs/phase2.yaml"
CONFIG_PHASE3 = "configs/phase3.yaml"


def sumo_available() -> bool:
    return bool(os.environ.get("SUMO_HOME")) or shutil.which("sumo") is not None


def pytest_collection_modifyitems(config, items):
    if sumo_available():
        return
    skip = pytest.mark.skip(reason="SUMO not installed (SUMO_HOME unset)")
    for item in items:
        if "sumo" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def exp_cfg() -> ExperimentCfg:
    return load_experiment(CONFIG)


@pytest.fixture(scope="session")
def exp2_cfg() -> ExperimentCfg:
    return load_experiment(CONFIG_PHASE2)


@pytest.fixture(scope="session")
def exp3_cfg() -> ExperimentCfg:
    return load_experiment(CONFIG_PHASE3)


@pytest.fixture(scope="session")
def exp4_cfg() -> ExperimentCfg:
    return load_experiment("configs/phase4.yaml")


@pytest.fixture(scope="session")
def forecast_cfg(exp3_cfg):
    return exp3_cfg.forecast


@pytest.fixture(scope="session")
def obs_cfg(exp2_cfg) -> ObservationCfg:
    return exp2_cfg.observation


@pytest.fixture(scope="session")
def inter_cfg(exp_cfg) -> IntersectionCfg:
    return exp_cfg.intersection


@pytest.fixture(scope="session")
def demand_cfg(exp_cfg) -> DemandCfg:
    return exp_cfg.demand


@pytest.fixture(scope="session")
def incidents_cfg(exp_cfg) -> IncidentsCfg:
    return exp_cfg.incidents


def with_updates(model, **updates):
    """Return a re-validated copy of a frozen pydantic model with nested dict updates."""
    data = model.model_dump()

    def merge(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                merge(d[k], v)
            else:
                d[k] = v

    merge(data, updates)
    return type(model).model_validate(data)
