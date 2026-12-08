"""SimulationRunner: one controller on one day, with incidents and logging.

Owns the SUMO lifecycle so every controller (baselines now, RL later) runs under identical
conditions: same network, routes, incident schedule, SUMO seed and logging.

Outputs in <results_dir>/<run_name>/<date>/:
  steps.csv.gz   per-step, per-approach log (see src/eval/step_logger.py)
  trips.csv.gz   compact per-vehicle tripinfo
  incidents.csv  per-incident peak queue and recovery time
  summary.json   day metrics (see src/eval/summary.py)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

import sumolib

from src.common.config import ExperimentCfg
from src.common.seeding import sumo_seed
from src.demand.calendar import day_info
from src.demand.generator import ROUTES_FILE
from src.demand.incidents import INCIDENTS_FILE, IncidentInjector, load_schedule
from src.env.controller import Controller
from src.env.network import NetworkInfo
from src.eval.step_logger import StepLogger
from src.eval.summary import read_tripinfo, summarize


class SimHook(Protocol):
    """Extra observer of a run (e.g. the simulated camera). Must not change the simulation."""

    def on_start(self, traci, t: float, info, net: NetworkInfo, injector: IncidentInjector | None) -> None: ...

    def on_step(self, t: float) -> None: ...

    def on_end(self, out_dir: Path) -> dict: ...


@dataclass
class RunResult:
    run_name: str
    date: date
    out_dir: Path
    summary: dict
    wall_s: float


def traci_module(use_libsumo: bool, gui: bool):
    if use_libsumo and not gui:
        import libsumo
        return libsumo
    import traci
    return traci


def run_name(controller: str, use_incidents: bool) -> str:
    return controller if use_incidents else f"{controller}_noinc"


class SimulationRunner:
    def __init__(self, cfg: ExperimentCfg, day: date, controller: Controller, *,
                 use_incidents: bool | None = None, begin_s: int | None = None,
                 end_s: int | None = None, out_root: Path | None = None, keep_tripinfo_xml: bool = False,
                 hooks: list[SimHook] | None = None):
        self.cfg = cfg
        self.day = day
        self.controller = controller
        self.use_incidents = cfg.run.use_incidents if use_incidents is None else use_incidents
        self.begin_s = cfg.run.begin_s if begin_s is None else begin_s
        self.end_s = cfg.run.end_s if end_s is None else end_s
        self.net_dir = cfg.abs_path(cfg.paths.net_dir)
        self.day_dir = cfg.abs_path(cfg.paths.days_dir) / day.isoformat()
        root = out_root or cfg.abs_path(cfg.paths.results_dir)
        self.name = run_name(controller.name, self.use_incidents)
        self.out_dir = root / self.name / day.isoformat()
        self.raw_dir = root / "raw"
        self.keep_tripinfo_xml = keep_tripinfo_xml
        self.hooks = hooks or []

    def _cmd(self, net: NetworkInfo, tripinfo: Path) -> list[str]:
        sim = self.cfg.intersection.sim
        binary = sumolib.checkBinary("sumo-gui" if self.cfg.run.gui else "sumo")
        return [
            binary,
            "-n", str(self.net_dir / net.net_file),
            "-r", str(self.day_dir / ROUTES_FILE),
            "-a", ",".join(str(self.net_dir / f) for f in [net.tls_file, net.det_file]
                           + ([net.decor_file] if self.cfg.run.gui else [])),
            "--begin", str(self.begin_s), "--end", str(self.end_s),
            "--step-length", str(sim.step_length_s),
            "--seed", str(sumo_seed(self.cfg.seed, self.day)),
            "--time-to-teleport", str(sim.time_to_teleport_s),
            "--waiting-time-memory", str(sim.waiting_time_memory_s),
            "--tripinfo-output", str(tripinfo),
            "--tripinfo-output.write-unfinished", "true",
            "--no-step-log", "true", "--no-warnings", "true",
            "--duration-log.disable", "true",
        ] + (["--delay", str(self.cfg.run.gui_delay_ms)] if self.cfg.run.gui else [])

    def run(self) -> RunResult:
        wall0 = time.perf_counter()
        net = NetworkInfo.load(self.net_dir)
        info = day_info(self.day, self.cfg.demand)
        tc = traci_module(self.cfg.run.use_libsumo, self.cfg.run.gui)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        tripinfo = self.raw_dir / f"{self.name}_{self.day.isoformat()}_tripinfo.xml"
        incidents = load_schedule(self.day_dir / INCIDENTS_FILE) if self.use_incidents else []
        incidents = [c for c in incidents if c.start_s < self.end_s and c.end_s > self.begin_s]

        tc.start(self._cmd(net, tripinfo))
        try:
            injector = IncidentInjector(incidents, self.cfg.intersection, net, tc) if self.use_incidents else None
            if injector:
                injector.setup()
            logger = StepLogger(net, tc, self.cfg.run.log_interval_s, injector)
            t = tc.simulation.getTime()
            self.controller.on_start(tc, t, info, net)
            for h in self.hooks:
                h.on_start(tc, t, info, net, injector)
            while t < self.end_s:
                self.controller.on_step(t)
                tc.simulationStep()
                t = tc.simulation.getTime()
                if injector:
                    injector.step(t)
                logger.on_step(t)
                for h in self.hooks:
                    h.on_step(t)
        finally:
            tc.close()
            if hasattr(self.controller, "close"):
                self.controller.close()  # flushes the decision log

        self.out_dir.mkdir(parents=True, exist_ok=True)
        steps = logger.save(self.out_dir / "steps.csv.gz")
        trips = read_tripinfo(tripinfo)
        trips.to_csv(self.out_dir / "trips.csv.gz", index=False)
        if not self.keep_tripinfo_xml:
            tripinfo.unlink()  # intermediate SUMO output; compact copy saved as trips.csv.gz
        summary, inc_df = summarize(steps, trips, incidents, self.cfg.run.log_interval_s, net.approaches,
                                    injector.effective_start if injector else None)
        inc_df.to_csv(self.out_dir / "incidents.csv", index=False)
        extra: dict = self.controller.summary() if hasattr(self.controller, "summary") else {}
        for h in self.hooks:
            extra.update(h.on_end(self.out_dir))
        wall = time.perf_counter() - wall0
        summary = {
            "run": self.name, "controller": self.controller.name, "date": self.day.isoformat(),
            "label": info.label, "split": info.split, "use_incidents": self.use_incidents,
            "rerouted_by_incidents": injector.rerouted if injector else 0,
            "wall_s": round(wall, 1), **summary, **extra,
        }
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return RunResult(self.name, self.day, self.out_dir, summary, wall)
