"""Typed configuration models (pydantic) and YAML loading.

All experiment parameters live in YAML under configs/; nothing is hard-coded.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
TURNS = ("L", "T", "R", "U")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------- intersection
PhaseKind = Literal["through", "left", "approach"]


class PhaseCfg(_Strict):
    name: str
    movements: list[str]
    kind: PhaseKind                 # approach = one road at a time (all its signal-controlled movements)


class PedestrianCfg(_Strict):
    walk_s: float
    speed_mps: float


class TimingCfg(_Strict):
    flash_green_s: int = Field(default=0, ge=0)   # flashing green before amber (whole seconds)
    yellow_s: float
    all_red_s: float
    min_green_s: float
    max_green_s: dict[PhaseKind, float]
    max_red_s: float
    pedestrian: PedestrianCfg

    @property
    def clearance_s(self) -> float:
        """Fixed sequence after every green: flashing green + amber + all-red."""
        return self.flash_green_s + self.yellow_s + self.all_red_s


class ActuatedCfg(_Strict):
    max_gap_s: float
    detector_gap_s: float
    passing_time_s: float


class ActuatedTimingCfg(_Strict):
    """A re-timing of SUMO's actuated program (same meaning as src.baselines.actuated.ActuatedTiming)."""
    min_green_s: float
    max_green_s: float
    max_gap_s: float


class WebsterCfg(_Strict):
    saturation_flow_vphpl: float
    left_saturation_factor: float
    startup_lost_s: float
    effective_green_extension_s: float
    cycle_min_s: float
    cycle_max_s: float
    periods: dict[Literal["regular", "ramadan"], list[tuple[float, float]]]

    @model_validator(mode="after")
    def _periods_cover_day(self) -> "WebsterCfg":
        for key, periods in self.periods.items():
            if periods[0][0] != 0 or periods[-1][1] != 24:
                raise ValueError(f"webster.periods.{key} must cover 0-24 h")
            for (a0, a1), (b0, _) in zip(periods, periods[1:]):
                if a1 != b0 or a0 >= a1:
                    raise ValueError(f"webster.periods.{key} must be contiguous and increasing")
        return self


class DetectorCfg(_Strict):
    e2_length_m: float
    upstream_loop_pos_m: float


class SimCfg(_Strict):
    step_length_s: float
    time_to_teleport_s: float
    waiting_time_memory_s: float


class IntersectionCfg(_Strict):
    name: str
    approaches: list[str]
    approach_length_m: float
    speed_limit_mps: float
    lane_width_m: float
    lanes_per_direction: int = Field(ge=2)   # signal-controlled lanes at the stop line: through..., left
    median_m: float = Field(ge=0)
    free_right_lane: bool                    # own right-turn lane (barriers), never stops for the signal
    u_turn: bool                             # own U-turn lane around the median nose before the junction
    u_turn_m: float                          # U-turn opening, from the junction centre
    u_bay_m: float                           # length of the U-turn lane before the opening
    barrier_m: float                         # drawn concrete barriers beside the right-turn lane (GUI)
    fixed_order: bool                        # phases always run in the listed order
    phases: list[PhaseCfg]
    timing: TimingCfg
    actuated: ActuatedCfg
    webster: WebsterCfg
    detectors: DetectorCfg
    sim: SimCfg

    @property
    def in_lanes(self) -> int:
        """Signal-controlled lanes per approach at the stop line (what the camera observes)."""
        return self.lanes_per_direction

    @property
    def out_lanes(self) -> int:
        return self.lanes_per_direction

    @property
    def crossing_width_m(self) -> float:
        """Pedestrian crossing: one carriageway (incl. the right-turn lane) to the median refuge."""
        return (self.lanes_per_direction + int(self.free_right_lane)) * self.lane_width_m

    @property
    def pedestrian_min_green_s(self) -> float:
        p = self.timing.pedestrian
        return p.walk_s + self.crossing_width_m / p.speed_mps

    def min_green_for(self, phase: PhaseCfg) -> float:
        """Minimum green: pedestrian minimum applies to through and one-road-at-a-time phases."""
        base = self.timing.min_green_s
        if phase.kind in ("through", "approach"):
            return max(base, self.pedestrian_min_green_s)
        return base

    def max_green_for(self, phase: PhaseCfg) -> float:
        return self.timing.max_green_s[phase.kind]


# ---------------------------------------------------------------- demand
class DateRange(_Strict):
    start: date
    end: date
    kind: Literal["normal", "ramadan"] = "normal"


class EventWindow(_Strict):
    start_h: float
    end_h: float
    multipliers: dict[str, float]


class EventDay(_Strict):
    date: date
    windows: list[EventWindow]


class CalendarCfg(_Strict):
    ranges: list[DateRange]
    weekend_days: list[Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]]
    school_holidays: list[DateRange] = []
    event_days: list[EventDay] = []


class SplitCfg(_Strict):
    val: list[date]
    test: list[date]


class PrayerCfg(_Strict):
    latitude: float
    longitude: float
    utc_offset_h: float
    fajr_angle_deg: float
    isha_offset_min: float
    isha_offset_ramadan_min: float
    asr_shadow_factor: float


class ApproachDemand(_Strict):
    peak_vph: float
    turns: dict[Literal["L", "T", "R", "U"], float]

    @model_validator(mode="after")
    def _ratios_sum_to_one(self) -> "ApproachDemand":
        if abs(sum(self.turns.values()) - 1.0) > 1e-6:
            raise ValueError("turning ratios must sum to 1")
        return self


class TimeWindow(_Strict):
    start_h: float
    end_h: float
    multipliers: dict[str, float] = {}
    factor: float = 1.0
    add: float = 0.0


class SchoolOverlay(_Strict):
    regular: list[TimeWindow]
    ramadan: list[TimeWindow]


class DailyPrayerOverlay(_Strict):
    weight: float
    dip_depth: float
    duration_min: float


class JumuahOverlay(_Strict):
    pre_min: float
    post_min: float
    factor: float
    rebound_min: float
    rebound_factor: float


class RamadanOverlay(_Strict):
    pre_iftar_start_min: float
    pre_iftar_end_min: float
    pre_iftar_factor: float
    iftar_dip_min: float
    iftar_factor: float
    late_night_start_after_isha_min: float
    late_night_end_h: float
    late_night_factor: float
    weekend_day_factor: float


class OverlaysCfg(_Strict):
    thursday_evening: TimeWindow
    school: SchoolOverlay
    daily_prayer: DailyPrayerOverlay
    jumuah: JumuahOverlay
    ramadan: RamadanOverlay
    ramp_min: float


class NoiseCfg(_Strict):
    interval_min: int
    day_sigma: float
    interval_sigma: float
    interval_ar1: float = Field(ge=0.0, lt=1.0)


class VehicleType(_Strict):
    share: float
    pcu: float
    length: float
    accel: float
    decel: float
    sigma: float
    minGap: float


class PeakBoostCfg(_Strict):
    """Heavier peaks: level x (1 + (factor-1) * ramp), ramp 0 below `threshold`, 1 at level 1."""
    factor: float = Field(ge=1.0)
    threshold: float = Field(ge=0.0, lt=1.0)


class DemandCfg(_Strict):
    calendar: CalendarCfg
    split: SplitCfg
    prayer: PrayerCfg
    approaches: dict[str, ApproachDemand]
    directional_bias: list[TimeWindow]
    profiles: dict[Literal["weekday", "weekend", "ramadan"], list[float]]
    overlays: OverlaysCfg
    noise: NoiseCfg
    vehicle_mix: dict[str, VehicleType]
    peak_boost: PeakBoostCfg | None = None

    @model_validator(mode="after")
    def _check(self) -> "DemandCfg":
        for k, v in self.profiles.items():
            if len(v) != 24:
                raise ValueError(f"profile {k} needs 24 hourly values")
        if abs(sum(v.share for v in self.vehicle_mix.values()) - 1.0) > 1e-6:
            raise ValueError("vehicle_mix shares must sum to 1")
        if 60 % self.noise.interval_min:
            raise ValueError("noise.interval_min must divide 60")
        return self


# ---------------------------------------------------------------- incidents
class StalledCfg(_Strict):
    rate_per_day: float
    duration_min: tuple[float, float]
    lanes: list[int]
    position_from_stopline_m: tuple[float, float]


class ClosureCfg(_Strict):
    rate_per_day: float
    duration_min: tuple[float, float]
    lanes: list[int]


class SurgeCfg(_Strict):
    rate_per_day: float
    duration_min: tuple[float, float]
    multiplier: tuple[float, float]


class IncidentsCfg(_Strict):
    enabled: bool
    active_window_h: tuple[float, float]
    min_gap_same_approach_min: float
    stalled_vehicle: StalledCfg
    lane_closure: ClosureCfg
    demand_surge: SurgeCfg


# ---------------------------------------------------------------- observation
class CameraCfg(_Strict):
    zone_length_m: float
    interval_s: int = Field(ge=1)
    latency_s: int = Field(ge=0)
    # Decide-fast test (owner OK, 2026-12-04): a camera "virtual detector" on the line where SUMO's
    # actuated detectors sit (~2 s of travel before the stop line); adds LaneObservation.gap_s.
    gap_detector: bool = False


class RulesCfg(_Strict):
    halt_speed_mps: float
    stopped_vehicle_min_s: float
    stopped_min_clear_gap_m: float
    blocked_window_s: float
    large_vtypes: list[str]


class DetectionCfg(_Strict):
    p_near: float = Field(ge=0, le=1)
    p_far: float = Field(ge=0, le=1)


class OcclusionCfg(_Strict):
    p_hidden_behind_large: float = Field(ge=0, le=1)
    max_gap_m: float


class FlagNoiseCfg(_Strict):
    miss_prob: float = Field(ge=0, le=1)
    false_alarm_per_lane_hour: float = Field(ge=0)
    false_alarm_duration_s: tuple[float, float]


class NoiseModelCfg(_Strict):
    enabled: bool
    detection: DetectionCfg
    occlusion: OcclusionCfg
    false_positives_per_obs: float = Field(ge=0)
    false_positive_halted_share: float = Field(ge=0, le=1)
    speed_rel_sd: float = Field(ge=0)
    flow_false_per_obs: float = Field(ge=0)
    # Phase 6 (optional; defaults keep the Phase 2 behaviour and random stream): measured flow recall
    # instead of the detection probability at the zone ends, and phantom events per true event
    # (tracker id switches / duplicates scale with traffic)
    flow_in_recall: float | None = Field(default=None, ge=0, le=1)
    flow_out_recall: float | None = Field(default=None, ge=0, le=1)
    flow_in_phantom_per_vehicle: float = Field(default=0.0, ge=0)
    flow_out_phantom_per_vehicle: float = Field(default=0.0, ge=0)
    gap_phantom_per_s: float = Field(default=0.0, ge=0)   # virtual detector: false crossings per second
    frame_dropout_prob: float = Field(ge=0, le=1)
    confidence_sd: float = Field(ge=0)
    flags: FlagNoiseCfg


class OutageCfg(_Strict):
    rate_per_day: float = Field(ge=0)
    duration_s: tuple[float, float]


class DustCfg(_Strict):
    rate_per_day: float = Field(ge=0)
    duration_min: tuple[float, float]
    detection_factor: tuple[float, float]


class GlareCfg(_Strict):
    prob_per_event: float = Field(ge=0, le=1)
    duration_min: tuple[float, float]
    detection_factor: tuple[float, float]
    sunrise_approach: str
    sunset_approach: str


class ConditionsCfg(_Strict):
    outages: OutageCfg
    dust: DustCfg
    glare: GlareCfg


class ObservationCfg(_Strict):
    camera: CameraCfg
    rules: RulesCfg
    noise: NoiseModelCfg
    conditions: ConditionsCfg

    @model_validator(mode="after")
    def _latency(self) -> "ObservationCfg":
        # a decision every interval_s sees a frame exactly latency_s old; latency == interval also works
        # (1-s frames with 1 s latency: the frame captured at t-1 arrives at t)
        if self.camera.latency_s > self.camera.interval_s:
            raise ValueError("camera.latency_s must not exceed camera.interval_s")
        return self


# ---------------------------------------------------------------- forecast
class XGBCfg(_Strict):
    n_estimators: int
    learning_rate: float
    max_depth: int
    subsample: float
    colsample_bytree: float
    min_child_weight: float
    early_stopping_rounds: int


class ForecasterCfg(_Strict):
    issue_every_min: int = Field(ge=1)
    window_min: int = Field(ge=1)
    horizons_min: list[int]
    lags_min: list[int]
    min_coverage: float = Field(ge=0, le=1)
    xgboost: XGBCfg

    @model_validator(mode="after")
    def _horizons(self) -> "ForecasterCfg":
        if any(h < self.window_min for h in self.horizons_min):
            raise ValueError("every horizon must be >= window_min (forecast windows lie in the future)")
        if self.window_min not in self.lags_min:
            raise ValueError("lags_min must include window_min (used by the last-value baseline)")
        return self


class TrustCfg(_Strict):
    residual_window_min: int = Field(ge=1)
    score_full_trust: float
    score_zero_trust: float
    anomaly_score: float
    anomaly_min_minutes: int = Field(ge=1)
    incident_trust_cap: float = Field(ge=0, le=1)
    incident_hold_min: int = Field(ge=0)
    incident_min_flagged_s: float = Field(ge=0)
    saturation_queue_per_lane: int = Field(ge=1)
    saturation_frame_share: float = Field(ge=0, le=1)
    saturation_min_minutes: int = Field(ge=1)
    saturation_trust_cap: float = Field(ge=0, le=1)
    recovery_per_min: float = Field(gt=0, le=1)
    min_scale_vph: float = Field(gt=0)

    @model_validator(mode="after")
    def _order(self) -> "TrustCfg":
        if not self.score_full_trust < self.score_zero_trust:
            raise ValueError("score_full_trust must be < score_zero_trust")
        return self


class ForecastCfg(_Strict):
    camera_logs_dir: Path
    forecaster: ForecasterCfg
    trust: TrustCfg


# ---------------------------------------------------------------- RL (Phase 4)
class EpisodeIncidentsCfg(_Strict):
    stalled_vehicle: float = Field(ge=0)
    lane_closure: float = Field(ge=0)
    demand_surge: float = Field(ge=0)


class RLEnvCfg(_Strict):
    decision_interval_s: int = Field(ge=1)
    episode_len_s: int = Field(ge=60)
    warmup_s: int = Field(ge=0)
    peak_episode_share: float = Field(ge=0, le=1)
    peak_lead_min: tuple[float, float]
    day_start_h: float
    day_end_h: float
    heavy_share: float = Field(ge=0, le=1)
    incidents_per_episode: EpisodeIncidentsCfg


class HeavyCfg(_Strict):
    days_dir: Path
    peak_boost: PeakBoostCfg


class RewardCfg(_Strict):
    queue_scale: float = Field(gt=0)
    queue_weight: float = Field(ge=0)
    fairness_limit_s: float = Field(gt=0)
    fairness_weight: float = Field(ge=0)


class SafetyLayerCfg(_Strict):
    max_red_margin_s: float = Field(ge=0)


class FallbackCfg(_Strict):
    min_confidence: float = Field(ge=0, le=1)
    enter_after: int = Field(ge=1)
    exit_after: int = Field(ge=1)


class ModesCfg(_Strict):
    forecast_trust_min: float = Field(ge=0, le=1)


class StateNormCfg(_Strict):
    count: float
    flow_per_obs: float
    speed: float
    forecast_vph: float
    time_in_phase_s: float
    red_s: float
    gap_s: float = 10.0                       # 'gap' block: virtual-detector gap, capped and scaled by this


STATE_BLOCKS = ("live", "forecast", "trust", "phase", "calendar", "gap")


class StateCfg(_Strict):
    variants: dict[str, list[Literal["live", "forecast", "trust", "phase", "calendar", "gap"]]]
    norm: StateNormCfg


class DQNCfg(_Strict):
    learning_rate: float
    buffer_size: int
    learning_starts: int
    batch_size: int
    gamma: float
    train_freq: int
    gradient_steps: int
    target_update_interval: int
    exploration_fraction: float
    exploration_final_eps: float
    net_arch: list[int]


class PPOCfg(_Strict):
    learning_rate: float
    n_steps: int
    batch_size: int
    n_epochs: int
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    net_arch: list[int]


class BCCfg(_Strict):
    """Behaviour-cloning warm start from SUMO actuated, then PPO fine-tuning."""
    demo_episodes: int = Field(ge=1)
    demo_seed: int
    demo_workers: int = Field(ge=1)
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    val_share: float = Field(ge=0, lt=1)
    value_weight: float = Field(ge=0)
    critic_warmup_steps: int = Field(ge=0)
    timesteps: int = Field(ge=0)              # PPO budget per run (incl. critic warm-up)
    select_checkpoints: list[int]             # checkpoints compared on val days; best one is kept
    select_metric: str                        # day-summary metric to minimise (mean over val days)
    finetune: PPOCfg


class AgentCfg(_Strict):
    algo: Literal["dqn", "ppo"]
    n_envs: int = Field(ge=1)
    seeds: list[int]
    pilot_timesteps: int
    checkpoint_every: int = Field(ge=1)
    dqn: DQNCfg
    ppo: PPOCfg | None = None
    bc: BCCfg | None = None


class RLCfg(_Strict):
    env: RLEnvCfg
    heavy: HeavyCfg
    reward: RewardCfg
    safety: SafetyLayerCfg
    fallback: FallbackCfg
    modes: ModesCfg
    state: StateCfg
    agent: AgentCfg


# ---------------------------------------------------------------- experiment
class PathsCfg(_Strict):
    net_dir: Path
    days_dir: Path
    results_dir: Path
    models_dir: Path | None = None              # trained RL models (default: <results_dir>/models)
    baselines_dir: Path = Path("results/phase1")  # fixed/actuated runs to compare RL against


class ScenarioCfg(_Strict):
    """Evaluation scenario (Phase 5). Separates what the controllers KNOW from what HAPPENS:
    peak_boost  heavier recurring demand: part of the known demand model (cfg.demand), so day
                generation, Webster plans and peak-onset windows all use it
    events      unannounced events: added ONLY when generating the days (generation_demand);
                no controller, planner or forecaster is told about them"""
    name: str
    peak_boost: PeakBoostCfg | None = None
    events: list[EventDay] = []


class RunCfg(_Strict):
    controllers: list[Literal["fixed", "actuated"]]
    days: str | list[date]
    use_incidents: bool
    use_libsumo: bool
    gui: bool
    gui_delay_ms: int = 0           # sumo-gui playback delay per simulation step (only with gui: true)
    log_interval_s: int
    workers: int
    begin_s: int
    end_s: int


class ExperimentCfg(_Strict):
    seed: int
    intersection: IntersectionCfg
    demand: DemandCfg
    incidents: IncidentsCfg
    observation: ObservationCfg | None = None
    forecast: ForecastCfg | None = None
    rl: RLCfg | None = None
    forecast_model_dir: Path | None = None
    paths: PathsCfg
    run: RunCfg
    scenario: ScenarioCfg | None = None
    # RL v2: re-time SUMO's actuated program wherever the RL harness hands control to it (warm-up,
    # fallback, recorded demonstrations). None = the default timing from intersection.yaml.
    harness_actuated_timing: ActuatedTimingCfg | None = None

    @model_validator(mode="after")
    def _camera_matches_detectors(self) -> "ExperimentCfg":
        if self.observation is not None:
            zone = self.observation.camera.zone_length_m
            if abs(zone - self.intersection.detectors.e2_length_m) > 1e-9:
                raise ValueError(f"observation camera.zone_length_m ({zone}) must equal intersection "
                                 f"detectors.e2_length_m; change both and rebuild the network")
        return self

    def abs_path(self, p: Path) -> Path:
        return p if p.is_absolute() else REPO_ROOT / p

    def models_dir(self) -> Path:
        return self.abs_path(self.paths.models_dir or self.paths.results_dir / "models")


def generation_demand(cfg: ExperimentCfg) -> DemandCfg:
    """Demand used to GENERATE the days: the known model plus the scenario's unannounced events
    (an event on a date that already has one replaces it)."""
    if cfg.scenario is None or not cfg.scenario.events:
        return cfg.demand
    new = {e.date for e in cfg.scenario.events}
    events = [e for e in cfg.demand.calendar.event_days if e.date not in new] + list(cfg.scenario.events)
    cal = cfg.demand.calendar.model_copy(update={"event_days": events})
    return cfg.demand.model_copy(update={"calendar": cal})


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_intersection(path: str | Path) -> IntersectionCfg:
    return IntersectionCfg.model_validate(_read_yaml(_resolve(path)))


def load_demand(path: str | Path) -> DemandCfg:
    return DemandCfg.model_validate(_read_yaml(_resolve(path)))


def load_incidents(path: str | Path) -> IncidentsCfg:
    return IncidentsCfg.model_validate(_read_yaml(_resolve(path)))


def load_experiment(path: str | Path) -> ExperimentCfg:
    """Load an experiment YAML; sub-config entries are paths to other YAML files."""
    raw = _read_yaml(_resolve(path))
    raw["intersection"] = _read_yaml(_resolve(raw["intersection"]))
    raw["demand"] = _read_yaml(_resolve(raw["demand"]))
    raw["incidents"] = _read_yaml(_resolve(raw["incidents"]))
    for key in ("observation", "forecast", "rl"):
        if raw.get(key):
            raw[key] = _read_yaml(_resolve(raw[key]))
    boost = (raw.get("scenario") or {}).get("peak_boost")
    if boost is not None:   # heavier recurring demand is part of the known demand model
        raw["demand"]["peak_boost"] = boost
    return ExperimentCfg.model_validate(raw)


def load_observation(path: str | Path) -> ObservationCfg:
    return ObservationCfg.model_validate(_read_yaml(_resolve(path)))
