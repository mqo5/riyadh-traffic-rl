# traffic-rl

Hybrid predictive + vision-based reinforcement-learning traffic signal control with explainability.
This is a research prototype for one signalized intersection in Riyadh, simulated in SUMO.

- A **forecast** (5–15 min ahead) lets the agent act before recurring congestion.
- **Live camera observations** handle unpredictable events (accidents, blocked lanes).
- A **trust gate** tells the agent how reliable the forecast is right now.
- Every decision is **logged and explained** in a dashboard.

**Results at a glance** (42 held-out simulated test days: normal, heavy and unannounced-event traffic;
paired comparisons with 95% bootstrap CIs; details in the phase sections below):

- **Camera pipeline** (YOLO11n + ByteTrack, UA-DETRAC eval split): recall 0.92, precision 0.97, vehicle-count
  error 0.16 per zone, 78 fps. Its measured errors are the noise model the agents train with.
- **Average wait per vehicle:** default actuated 46.8 s, tuned actuated 42.7 s, RL v3 (1-s decisions + camera
  virtual detector) 43.3 s. The agent beats default actuated control by 7.5% and ties tuned actuated on
  normal days, but stays 1–1.7 s behind it on heavy and event days.
- **Lessons:**
  - Deciding every 5 s instead of every 1 s costs about 8 s of wait, even for a perfect rule.
  - A well-tuned classic controller is a strong baseline.
  - The forecast's own contribution was about 0 in an ablation.
- **Safety** is enforced in code (min green, max red, clearance) and is never learned. The agent falls back to
  actuated control when the camera is unreliable.

All traffic demand is synthetic, shaped after Riyadh patterns (prayer times, Ramadan, school hours). Generated
days, per-day logs and trained agents are not in the repository; they are re-created from `configs/` and
fixed seeds with the commands below. The camera evaluation uses the [UA-DETRAC](https://detrac-db.rit.albany.edu/)
benchmark (non-commercial research use; the videos are not redistributed here, only a short demo GIF).

## Setup (Windows)

1. Install **SUMO 1.28** (https://eclipse.dev/sumo/) and check that `SUMO_HOME` is set:
   `echo $env:SUMO_HOME` should print `C:\Program Files (x86)\SUMO\`.
2. Create the venv with **Python 3.13** and install the dependencies:
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   The pip packages `sumolib`, `traci` and `libsumo` are pinned to the installed SUMO version.
   The SUMO installer puts `SUMO_HOME\tools` on `PYTHONPATH`, and its own libsumo copy cannot
   load inside a venv. `src/__init__.py` therefore moves those entries to the end of `sys.path`,
   so the pinned pip packages are always used.
3. Run the tests: `pytest`. The SUMO integration tests auto-skip if SUMO is missing.

## Phase 1 commands

```powershell
python scripts/build_network.py   --config configs/phase1.yaml   # net, signal programs, detectors
python scripts/generate_days.py   --config configs/phase1.yaml   # 62 days -> data/days/<date>/
python scripts/run_baselines.py   --config configs/phase1.yaml   # fixed + actuated, with incidents
python scripts/run_baselines.py   --config configs/phase1.yaml --no-incidents
python scripts/plot_phase1.py     --config configs/phase1.yaml   # results/phase1/plots/
```

Useful options:
- `--days all|train|val|test|2026-01-05,2026-01-22` picks which days to use.
- `run_baselines.py --controller fixed --begin 54000 --end 64800` runs one controller over part of a day (times in seconds).
- To watch a run in the GUI, set `run.use_libsumo: false` and `run.gui: true` in the config.
- `python scripts/preview_riyadh.py --config configs/riyadh_preview.yaml` opens the confirmed
  intersection layout in sumo-gui, with traffic.

All parameters live in `configs/*.yaml`, and the master seed is in `configs/phase1.yaml`. The same
config always produces identical files: day generation is checked by hashing all 62 day folders twice.

## Phase 2 commands

```powershell
python scripts/eval_observation.py --config configs/phase2.yaml   # camera vs truth on the train days
python scripts/plot_phase2.py      --config configs/phase2.yaml   # results/phase2/plots/
```

## Phase 3 commands

```powershell
python scripts/eval_observation.py --config configs/phase2.yaml --days all   # camera logs for every day
python scripts/train_forecaster.py --config configs/phase3.yaml              # train + compare with baselines
python scripts/eval_trust.py       --config configs/phase3.yaml --split val  # tune the trust gate
python scripts/eval_trust.py       --config configs/phase3.yaml --split test # final numbers
python scripts/plot_phase3.py      --config configs/phase3.yaml              # results/phase3/plots/
```

## Phase 4 commands

```powershell
python scripts/generate_days.py      --config configs/phase4.yaml --heavy      # heavy-demand days -> data/days_heavy/
python scripts/collect_demos.py      --config configs/phase4.yaml              # 400 actuated episodes -> results/phase4/demos/
python scripts/train_all.py          --config configs/phase4.yaml --init bc --tag rd600   # 3 variants x 3 seeds
python scripts/select_checkpoints.py --config configs/phase4.yaml --tag rd600  # early stopping on val days
python scripts/plot_phase4.py        --config configs/phase4.yaml --tag rd600  # results/phase4/plots/
tensorboard --logdir runs                                                       # live training curves
```

Tag `rd600` names this training run. `select_checkpoints.py` can be
interrupted and restarted: day runs that already finished are read back, not re-simulated.
One run: `python scripts/train_rl.py --variant hybrid --seed 1 --init bc --tag rd600`.
Evaluate any saved model on full days (with decision logs):
`python scripts/eval_rl.py --models hybrid_s1_rd600_best --days val`.
Watch a trained agent drive the intersection in sumo-gui (viewer only):
`python scripts/watch_rl.py --model hybrid_s1_rd600_best --day 2026-02-02 --begin 16:00 --end 17:00`.
Training itself runs without a GUI (8 parallel simulations at full speed); follow it in TensorBoard.

## Phase 5 commands

```powershell
python scripts/generate_days.py  --config configs/phase5_event.yaml --days test   # unannounced-event days -> data/days_event/
python scripts/run_phase5.py     --configs configs/phase5.yaml configs/phase5_heavy.yaml configs/phase5_event.yaml --tag rd600_best --workers 12
python scripts/analyze_phase5.py --tag rd600_best   # results/phase5/*.csv + report_tables.md
python scripts/plot_phase5.py    --tag rd600_best   # results/phase5/plots/
```

`run_phase5.py` skips runs whose `summary.json` exists, so it can be stopped and restarted. The heavy
days are the ones from Phase 4 (`data/days_heavy`, same seed and boost).

## Phase 6 commands

```powershell
# vision venv (CUDA torch + Ultralytics), separate from the RL venv; see requirements-cv.txt
python scripts/fetch_detrac.py   --config configs/phase6.yaml                 # 15 UA-DETRAC sequences (~1.6 GB)
.venv-cv\Scripts\python scripts/check_zones.py                                # draw the camera zones
.venv-cv\Scripts\python scripts/run_cv.py  --split dev                         # 6 detectors on the dev sequences
python scripts/eval_cv.py        --split dev                                  # choose detector + CV halt speed
.venv-cv\Scripts\python scripts/run_cv.py  --split eval --models yolo11n
python scripts/eval_cv.py        --split eval --model yolo11n                 # held-out numbers
python scripts/calibrate_cv.py                                                # -> configs/observation_cv.yaml
python scripts/eval_observation.py --config configs/phase6_obs_eval.yaml      # Phase 2 camera eval, calibrated noise
python scripts/plot_phase2.py      --config configs/phase6_obs_eval.yaml
python scripts/plot_phase6.py
.venv-cv\Scripts\python scripts/render_cv_demo.py --seq MVI_40772             # annotated demo video
python scripts/run_phase5.py --configs configs/phase6_rl_cv_noise.yaml --tag rd600_best --workers 12
python scripts/analyze_cv_noise.py                                            # frozen agents, calibrated camera
```

## RL v2 commands

```powershell
bash scripts/run_rl_v2.sh          # demos -> train (live, hybrid x 3 seeds) -> val selection -> 42 test days
                                   # -> v1 re-run with the calibrated camera (heavy/event); resumable
python scripts/analyze_rl_v2.py    # -> results/rl_v2/v2_report.md
python scripts/watch_rl.py --config configs/rl_v2.yaml --model live_s1_v2_best --day 2026-02-10 --begin 16:00 --end 17:00
```

## Repository layout

```
configs/        intersection, demand, incidents, observation, forecast, rl + one file per phase
scripts/        CLI entry points (build network, generate days, baselines, training, evaluation, plots)
src/common/     config models (pydantic), seeding, movement naming
src/demand/     prayer times, calendar, demand profiles, day generator, incidents
src/env/        network builder, signal timer, safety validator + safety layer, fallback, runner,
                RL state/reward, control harness, Gymnasium env, decision log
src/baselines/  Webster plans, fixed-time controller, SUMO actuated controller
src/observation/ ObservationSource format, SUMO ground truth, camera noise model, SimObservationSource
src/forecast/   per-minute inflow data, features, XGBoost forecaster, trust gate, live ForecastPipeline
src/agents/     RLController (trained agent as a controller), actuated demonstrations, behaviour cloning
src/eval/       per-step logger, day summary metrics, peak-onset metrics, camera + RL evaluation
src/explain/    decision log -> table, explanations from logged numbers, sensitivity (model test)
src/dashboard/  Streamlit app (replay, compare, trust & fallback, live, Phase 5 results)
src/vision/     camera zones (homography), YOLO + ByteTrack runner, GT tracks, tracks -> LaneObservation,
                CV-vs-truth matching and noise calibration, remote-zip fetcher
tests/          mirrors src/ (+ SUMO integration tests)
sumo/net/       generated network (git-ignored, rebuild with build_network.py)
data/days/      generated days (git-ignored, regenerate with generate_days.py)
results/phaseN/ summaries, plots, per-day logs (phase4: models/, demos/, logs/)
results/live/   live dashboard runs (one folder each)
results/dashboard_cache/  re-creatable dashboard caches
data/detrac/    UA-DETRAC frames + boxes (git-ignored, re-fetch with fetch_detrac.py)
```

## The intersection (typical Riyadh layout)

The intersection follows how signalized intersections in Riyadh actually work. The project owner
confirmed the layout in sumo-gui, using `scripts/preview_riyadh.py` and `configs/riyadh_preview.yaml`.

There are four roads (N, E, S, W), each 400 m long at **80 km/h**, divided by a 10 m median. From
the median to the kerb, each approach has these lanes:

| Lane | What it does |
|---|---|
| **U-turn lane** | Cut out of the median. It turns around the median nose **before** the intersection, into its own lane on the other side. It never waits for the signal and never meets other traffic. |
| **Left lane** and **2 through lanes** | The only signal-controlled lanes. The camera observes these 3 lanes per approach. |
| **Right-turn lane** | A short lane (about 33 m) at the corner, with concrete barriers beside it near the light. It never stops for the signal and gives way when joining the other road. |

**Signal.** One road at a time, in a **fixed order: N → E → S → W**. Each road's green serves its
through and left movements. Every green ends with a fixed sequence:
- **3 s flashing green**
- **3 s amber**
- **2 s all-red**

There are no countdown timers.

**Safety timing.** These values live in `configs/intersection.yaml` and are checked in code by
`src/env/safety_config.py` and the RL safety layer:
- **Minimum green** is 7 s. Every phase gets the **pedestrian minimum**: a 7 s walk plus 14 m (one
  carriageway, to the median refuge) at 1.2 m/s, which is 18.7 s.
- **Maximum green** is 50 s. **Maximum red** for any movement is 180 s: with three other roads at
  50 s, the worst red is 176 s.
- **No conflicting protected greens** are allowed. This is checked against SUMO's junction foe matrix.

**Camera zone.** It is the last 100 m before the stop line of each signal-controlled lane. The zone
crosses several short road sections: the stop-line section, the U-turn opening and the U-turn bay.
`NetworkInfo.zone_lanes` and `lane_offsets` describe these chains, so distances and the detectors
work across them.

**Demand.** The volumes did not need rescaling. Right turns (≈17%) and U-turns (≈7%) have their
own free lanes, so Webster's peak demand is about **0.90 of capacity** on weekday afternoons and
0.88 on Ramadan nights.

## Demand model (Riyadh)

Days are real calendar dates:
- 2026-01-04 → 2026-02-14: normal days, including 2 event days.
- 2026-02-18 → 2026-03-09: Ramadan 1447.

The weekend is Friday/Saturday. Prayer times are computed per date with the Umm al-Qura method
(Fajr 18.5°, Isha = Maghrib + 90 min, or + 120 min in Ramadan). The computed times match
published Riyadh tables within 1 minute.

The expected rate is built in layers (`src/demand/profiles.py`):
- **Weekday:** a morning peak (~07:00), then the main peak from 13:00 to 19:00, highest at 15:00–17:00, when government and private-sector work ends. School drop-off and dismissal bumps are added. Thursday evening is ×1.2.
- **Weekend:** quiet mornings and an evening peak from 18:00 to 24:00. Friday has a deep dip during Jumu'ah prayer, followed by a rebound.
- **Ramadan:**
  - The morning peak shifts to about 10:00.
  - There is a pre-iftar rush, then a near-empty road at Maghrib (iftar).
  - A late-night peak follows Taraweeh and lasts until about 01:30.
- **Daily prayers have no traffic effect by default** (`overlays.daily_prayer.weight: 0`). They are still computed, because they anchor the Jumu'ah, iftar and Taraweeh effects.
- **Event days** add directional surges in and out on specific approaches.

Noise is applied at two levels: a day-level lognormal factor, and per-5-min lognormal noise with
AR(1) correlation (φ = 0.7). Vehicles are then sampled as Poisson arrivals, with turning ratios and
a vehicle mix of car 92%, van 5% and bus 3%.

Each `data/days/<date>/` folder contains:
- `routes.rou.xml`
- `rates.csv`: expected and realized veh/h plus sampled counts per 5 min. This is the forecaster's ground truth.
- `meta.json`
- `incidents.json`

## Incidents

Incident schedules are sampled per day from their own seed stream, so **every controller sees the
exact same incidents**:

| Type | What happens in SUMO | Default |
|---|---|---|
| stalled vehicle | A blocker vehicle is stopped mid-lane, and drivers behind it merge around it. | 1.5/day, 3–15 min |
| lane closure | A blocker sits at the stop line. Drivers merge into the adjacent lane. Turns that only that lane serves are made straight instead. Right-turners stay in the kerb lane and pass into the free right lane. A driver caught on the stop-line section on the far side of the blocked lane takes a turn its own lane allows, as real drivers do. | 0.5/day, 20–60 min |
| demand surge | Extra Poisson vehicles arrive on one approach, at ×1.5–3 the expected flow. | 1/day, 10–30 min |

A blocker can only be inserted once its spot is free, for example after a standing queue
discharges. The log therefore flags an incident as active from the moment it actually takes effect.
`incidents.csv` records both the scheduled start and the effective start.

## Baselines

- **Fixed-time (Webster):** there is one plan per time-of-day period and day type (weekday, weekend,
  Ramadan). Plans are designed from the *expected* demand, the way an engineer would use historical
  averages.
  - The cycle comes from Webster's formula C₀ = (1.5L + 5)/(1 − Y), clamped to [100, 160] s.
  - With one road at a time, a road's critical flow ratio is the larger of its through flow per
    through lane and its left flow.
  - Greens are split in proportion to these ratios.
  - The lost time per phase is 2 s startup + 8 s clearance − 2 s extension. The flashing green
    counts as clearance, because drivers stop early on it.
  - Plans switch only at the end of a cycle. All plans are listed in `results/phase1/webster_plans.csv`.
- **Actuated:** SUMO's built-in gap-based actuated control, with green between min and max and a 3 s
  max-gap, in the same fixed order. The free right-turn lanes are excluded from actuation
  (`NO_DETECTOR`). Otherwise their cars, which have a yielding green in every phase, would extend
  every green to its maximum.

### Phase 1 results (Riyadh layout, 62 days)

Mean over days, from `results/phase1/summary_by_scenario.csv`:

| Scenario (days) | Fixed-time wait (s) | Actuated wait (s) | Fixed-time worst wait (s) | Actuated worst wait (s) |
|---|---|---|---|---|
| Weekday (29) | 52.0 | 40.4 | 631 | 390 |
| Weekend (11) | 37.8 | 31.4 | 499 | 257 |
| Ramadan weekday (14) | 40.7 | 35.0 | 433 | 307 |
| Ramadan weekend (6) | 38.9 | 32.9 | 387 | 258 |
| Event (2) | 83.8 | 55.8 | 743 | 485 |
| **All days** | **46.7** | **37.4** | | |

These are runs with incidents. Without incidents the all-day means are 41.6 s and 35.1 s.
- **Actuated wins on 61 of 62 days**, by about 20% on average waiting time. Throughput is the same,
  because both controllers serve all the demand over the day; the difference is how long vehicles
  wait.
- **Fixed-time suffers most from things its plan cannot know about.** On event days its average
  wait is 50% higher than actuated. After incidents it needs about twice as long to recover
  (`plots/incident_recovery.png`). On the event day 2026-01-22 its queues stay high until midnight.
- **Ramadan nights are the hardest period.** From about 22:00 to midnight demand stays near
  capacity for hours, so queues grow to about 200 vehicles under both controllers
  (`plots/day_timeline_2026-02-22.png`).
- **Teleports.** 10 in 248 day-runs, about 10 million vehicles. They are SUMO collision teleports
  during lane changes in heavy queues, not jams.

## Logged data and metric definitions

`results/phase1/<run>/<date>/`, where `<run>` is `fixed`, `actuated`, `fixed_noinc` or `actuated_noinc`, contains:
- `steps.csv.gz`: one row per 5 s and approach, with these columns:
  - queue (vehicles with speed < 0.1 m/s), vehicle count
  - waiting-time sum, max accumulated wait
  - arrivals (upstream loop), departures (stop-line loop)
  - insertion backlog
  - phase/stage
  - incident flags (active, type, lane, id)
  - cumulative teleports
- `trips.csv.gz`: per-vehicle wait, time loss and depart delay, from SUMO tripinfo.
- `incidents.csv`: scheduled and effective start, end, peak queue and recovery time for each incident.
- `summary.json`: the day metrics.

Metric definitions (`src/eval/summary.py`). Every controller comparison uses exactly these:

| Metric | Definition |
|---|---|
| avg_wait_s | mean SUMO `waitingTime` per finished trip |
| avg_time_loss_s | mean delay vs. free-flow per finished trip |
| avg_queue_veh | time-mean of total queued vehicles over all approaches |
| throughput_veh | vehicles crossing the stop line |
| max_wait_<A>_s | longest accumulated wait of any vehicle on approach A (fairness) |
| recovery_s | time after the incident ends until the approach's 5-min mean queue is ≤ 1.1 × its 10-min pre-incident mean + 1 vehicle (NaN if not within 1 h) |
| teleports | SUMO teleports (should be 0) |

`results/phase1/summary_<run>.csv` holds one row per day, and `summary_by_scenario.csv` holds the
means per scenario.

## Observation layer (Phase 2)

The simulated and the real camera both produce the same **frozen** format
(`src/observation/base.py`). Changing it requires the owner's approval (hard rule 3).

Each incoming lane gets one `LaneObservation` describing the camera zone, the last 100 m before
the stop line:

| Field | Meaning |
|---|---|
| valid | False if the lane's camera frame is missing (dropout or outage). Then numbers are None, flags are False and confidence is 0. |
| vehicle_count | vehicles seen in the zone |
| queue_length | stopped vehicles (speed < 0.1 m/s) seen in the zone |
| mean_speed | mean speed of seen vehicles in m/s (None if none are seen) |
| flow_in / flow_out | vehicles entering the zone / crossing the stop line since the previous observation |
| lane_blocked | vehicles waited through ≥ 15 s of green and nobody crossed the stop line |
| stopped_vehicle | a vehicle stayed stationary through ≥ 20 s of green with ≥ 10 m of free road ahead |
| confidence | the camera's own reliability estimate, from 0 to 1 |

`IntersectionObservation` bundles all 12 lanes. It carries a capture time and a delivery time,
because the camera delivers each observation 1 s late. Observations arrive every 5 s.

**Incident rules.** The flags use the same rules the real CV pipeline will use in Phase 6. Green
seconds are *accumulated across cycles*, so short actuated greens still add up. A queued car has
its leader right in front of it, so it never counts as a stopped vehicle.

**Noise model** (`configs/observation.yaml`, placeholders until Phase 6 calibrates them):
- Detection: probability 0.98 at the stop line, falling to 0.85 at 100 m.
- Occlusion: a vehicle right behind a van or bus is hidden with probability 0.35.
- Errors: phantom vehicles and phantom line crossings, plus 10% speed error.
- Missing frames: per-frame dropouts of 1%, and camera outages of 1–15 min.
- Flags: 10% of incident-flag episodes are missed, plus 0.05 false alarms per lane-hour.
- Degradation episodes, sampled per day:
  - dust storms affect all cameras;
  - low-sun glare affects the east-facing camera at sunrise and the west-facing camera at sunset.

  Both reduce detection.

The reported confidence is computed only from what the camera itself can know: image quality and
the occlusion it can see. It never uses the true error. Noise and camera conditions have their own
seed streams.

**Evaluation** (`src/eval/obs_eval.py`, `results/phase2/`) compares the camera with ground truth:
- count, queue and speed errors;
- 15-min inflow error (WAPE), which is what the Phase 3 trust gate will compare;
- flag precision and recall against the rules applied to true data;
- end-to-end incident detection (recall and delay);
- false alarms per lane-hour.

The rules were tuned on the **train** days only, so val and test stay untouched.

### Phase 2 results (Riyadh layout, 62 days, actuated control)

From `results/phase2/obs_overall.csv`.

| Metric | Value |
|---|---|
| Frames available | 99.0% |
| Count error per lane (MAE, vehicles) | 0.17 |
| Queue error per lane (MAE, vehicles) | 0.12 |
| 15-min inflow error (WAPE) | 12.2% |
| Stop-line crossings error (WAPE) | 4.2% |
| Confidence: normal / dust or glare | 0.91 / 0.59 |
| Stalled vehicle in the camera zone: detected, median delay | 100% (62), 83 s | 98% (61), 83 s |
| Lane closure: detected, median delay | 98% (41), 103 s | 95% (41), 74 s |
| Stalled vehicle beyond the camera zone: detected | 0% (42) | 0% (42)* |
| False alarms per lane-hour (blocked / stopped flag) | 0.08 / 0.08 | 0.06 / 0.06 |

- **The camera carries over to the new geometry.** Its zone now spans three short road sections
  (the U-turn bay, the U-turn opening and the stop-line section).
- **Lane closures are detected later**: 103 s instead of 74 s. The flag needs 15 s of green with
  nobody crossing. With one road at a time, a lane gets green only once per 100–160 s cycle. The
  delays fall into two groups:
  - about 20 s when the closure starts just before that lane's green;
  - about 100 s when it has to wait for the next green.
- **Stalls further back than 100 m are never seen**, as expected: the camera does not look that far.
  The forecast and queue spill-back have to cover them.

\* An earlier version of `plot_phase2.py` reported 0.60 here. Days without incidents turned the
`in_camera_zone` column into an object column, and `~` (not) then gave wrong results. This is fixed.

## Forecaster and trust gate (Phase 3)

**What it predicts.** Every minute, for each approach, the forecaster predicts the inflow (veh/h)
over a 5-minute window ending 5, 10 and 15 minutes ahead. The truth is every vehicle that entered
the approach, *including* surge vehicles.

**What it is allowed to know.** It uses only the live camera's `flow_in`, corrected for missing
frames and for the camera's bias. The bias factor (camera/true = 0.96) is learned on train days.

Features:
- recent camera inflow over 5, 15, 30 and 60 min, plus the trend;
- the historical profile of the day type (train days only, event days excluded);
- today vs. the usual level;
- yesterday's camera counts;
- time of day, weekday, weekend, Ramadan, school day and Thursday;
- minutes to Dhuhr, Maghrib and Isha.

Event days are **not** announced to it, so events are a real test of the trust gate. Exactly the
same feature function runs offline (training) and live (`ForecastPipeline`), and a test checks that
both give identical forecasts.

**Model.** One XGBoost model per horizon. It is trained on the 41 train days, early-stopped on the 7
val days and reported on the 14 test days.

Test days, MAE in veh/h per approach:

| Method | 5 min | 10 min | 15 min |
|---|---|---|---|
| **XGBoost** | **78** | **80** | **82** |
| Historical profile | 91 | 91 | 91 |
| Last value | 102 | 108 | 115 |
| Same time yesterday | 146 | 146 | 146 |
| Unreachable floor (true underlying rate) | 62 | 62 | 62 |

The floor exists because arrivals are random (Poisson): no forecaster can predict them below it.
XGBoost closes about a third of the gap between the historical profile and that floor. Demand surges
are unforecastable by design (MAE about 600 for every method). Detecting them is the trust gate's job.

**Trust gate** (`src/forecast/trust.py`, `configs/forecast.yaml`). It runs every minute and per
approach, and also reports an overall value, which is the minimum over approaches.

1. Compare the 5-min forecast made 5 minutes ago with the camera's measurement of that window.
2. Scale the residual like count noise: `z = (obs - fc) / (phi * sqrt(12 * fc))`, with phi = 1.36
   fitted on val days.
3. The score is the mean |z| over the last 10 minutes. Score ≤ 1.5 gives full trust; score ≥ 3.5
   gives zero trust.
4. Caps:
   - **Incident flag** on any lane of the approach: trust is capped at 0.2. The flag must persist at
     least 30 s within a minute (debounced against camera false alarms).
   - **Camera zone saturated** for 2 minutes: trust is capped at 0.5. When the queue is longer than the
     100 m zone, cars enter the zone only as fast as the queue discharges, so `flow_in` measures
     capacity, not demand. The forecast then can't be verified.
5. Trust **drops immediately** and **recovers gradually** (+0.07/min, about 15 min). If the camera is
   missing, trust is held.
6. `anomaly` is raised on sustained large residuals, an incident flag, or sustained saturation.

Every update returns the numbers behind it (forecast, observation, z, score, reason), so
explanations can be built from logged values only.

Test days:

| Disturbance | n | Trust fell below 0.5 | Median delay |
|---|---|---|---|
| Demand surge | 16 | 81% | 8.4 min |
| Lane closure | 8 | 100% | 3.1 min |
| Stalled vehicle (in camera zone) | 15 | 100% | 2.4 min |
| Event window | 2 | 100% | 15 min |

In quiet periods mean trust is 0.97, and trust is below 0.5 for 2.5% of the time. Forecast error is
72 veh/h when trust = 1, against 101–142 when trust < 1.

The event delay is measured from the scheduled start of the event window. On 2026-02-07 the extra
traffic on E builds up gradually:
- inflow first clearly rises about 7 min after the window starts;
- trust is below 0.5 about 5 min after that.

The gate wants several minutes of evidence, so it does not react to random fluctuations.

## RL agent (Phase 4)

### What the agent controls

| | |
|---|---|
| **Action** | Every 5 s: **keep** the current green or go to the **next** road. Roads are served in the fixed order N→E→S→W (split phasing); a switch always inserts flashing green (3 s) + amber (3 s) + all-red (2 s). |
| **Reward** (training only, from SUMO's true state) | `-0.02 x stopped vehicles` minus a fairness penalty for every approach whose longest wait exceeds 90 s. |
| **Episodes** | 2 h on a random train day: 60% start 15–60 min before a recurring peak onset, and 30% are on heavy-demand days (peaks x1.15). Incidents are re-sampled every episode. Each episode begins with 10 min of actuated control so the network starts full. |

**State variants.** These are built from named blocks, the same blocks for training and evaluation:

| Variant | Blocks | Size |
|---|---|---|
| live-only | camera per lane, current phase, calendar | 127 |
| forecast-only | forecast per approach x 5/10/15 min, current phase, calendar | 32 |
| hybrid | camera + forecast + trust per approach, current phase, calendar | 148 |

The camera block holds, per signal lane (12 lanes; the free right-turn lanes are not signal
controlled): count, queue, speed, flows, blocked, stopped and confidence.

**Safety layer** (`src/env/safety_layer.py`, hard rule 1). This sits between the agent and the
signal and overrides any unsafe request:
- Minimum green, and the pedestrian minimum on through phases.
- Maximum green.
- Maximum red. Before granting an extension, it checks that every waiting approach can still be
  served within max red minus 5 s, using an earliest-deadline-first plan. If not, it forces the
  switch.

The agent cannot shorten a yellow or an all-red.

**Fallback** (`src/env/fallback.py`, hard rule 2). If any lane is missing or its camera confidence is
below 0.4 for 3 decisions in a row, SUMO's actuated program takes over. The agent gets control back
after 6 good decisions.

**Decision log.** Every decision is logged with:
- the scores of all 4 actions;
- what the agent asked for and what the safety layer allowed, with the reason;
- the fallback state, trust and forecast values.

The dashboard (Phase 5b) explains decisions only from these logged numbers.

### Why the agent is warm-started from actuated control

The first pilots learned from scratch with DQN, PPO, and DQN with gamma 0.99. All three learned to
ask for a switch at almost every decision. The safety layer then had to hold the minimum green 7,000
to 9,500 times per day, and every pilot ended far worse than actuated control.

Under the same reward, actuated scores better than all of them. So the reward was not the
problem: random exploration rarely discovers that *holding* a green pays off a minute later.

The fix is a behaviour-cloning warm start:
1. **Record demonstrations** (`scripts/collect_demos.py`). Record 400 training-style episodes with
   SUMO actuated in control, logged in the agent's own state and action format. The label at time t
   is the phase actuated shows green over the next 5 s. Decisions where the camera would trigger
   fallback are left out.
2. **Clone** (`src/agents/bc.py`). Train the PPO policy with cross-entropy on actuated's choice. Train
   the value head on the discounted return actuated achieved, so PPO doesn't start from a random
   critic.
3. **Fine-tune with PPO** (lr 5e-5, clip 0.1, no entropy bonus). For the first 200k steps the policy
   is frozen and only the critic learns. After that both learn, for 600k steps in total.
4. **Early stopping.** Checkpoints at 300k, 400k, 500k and 600k are run on the 7 val days. The one
   with the lowest average wait is kept (`models/<run>_best`). The same rule applies to every run.

Cloning accuracy on held-out demonstration episodes (Riyadh layout, keep/next actions):

| Variant | Action accuracy | Switch recall |
|---|---|---|
| live | 0.936–0.939 | 0.88–0.90 |
| hybrid | 0.935–0.942 | 0.87–0.91 |
| forecast | 0.900–0.906 | 0.76–0.83 |

Early pilots showed that DQN and PPO trained from scratch learned poorly (they switched at every
minimum green), that cloning actuated first gives a sensible start, and that fine-tuning after
cloning helps for a few hundred thousand steps and then drifts. That is why the budget is 600k
steps with early stopping on the val days.

### Results on the val days

Setup: 3 seeds per variant, the same days, incidents, camera conditions and training budget for
every run (hard rule 5). Values are the mean over seeds, with the seed sd in brackets. Data:
`compare_val_rd600.csv`, `eval_val_rd600_best.csv`, `selection_rd600.csv`, `plots/variants_val.png`.

**Tag `rd600`, 7 val days:**

| Controller | Avg wait (s) | Avg queue (veh) | Wait around peak onsets (s) | Worst single wait (s) | 95th pct wait (s) | Incident recovery (s) |
|---|---|---|---|---|---|---|
| Fixed-time | 51.2 | 31.0 | 36.2 | 596 | 174 | 599 |
| Actuated | 38.5 | 23.2 | **31.0** | 370 | 122 | 298 |
| RL live-only | 37.4 (0.6) | 22.5 | 31.3 | 379 | 109 | **280** |
| RL forecast-only | 60.5 (2.7) | 36.6 | 41.4 | 655 | 230 | 443 |
| **RL hybrid** | **36.4** (0.4) | **21.9** | **31.0** | **341** | **104** | 295 |

How to read this:
- **Hybrid beats actuated by 2.1 s (5.5%)** on average wait, and live-only by 1.2 s (3%). Both are
  better than actuated on all 7 val days; the biggest gain is on the busiest day (02-04: 50.3 s →
  44.5 s hybrid). Hybrid is ahead of live-only on 6 of 7 days, and its seeds agree closely (sd 0.4 s).
- **Hybrid also cuts the long waits:** worst single wait 341 s vs 370 s, 95th percentile 104 s vs
  122 s. With split phasing one road waits for three others, so long waits matter more here.
- **At peak onsets hybrid ties actuated** (31.0 s vs 31.0 s); live-only is 0.3 s behind. The
  forecast's main use case is tested again on the held-out test days and the heavy scenario (Phase 5).
- **Incident recovery** is about the same as actuated (280–295 s vs 298 s).
- **Forecast-only is still poor** (60.5 s) and gets worse with fine-tuning (all seeds chose 300k;
  600k reaches ~90 s). Kept as the comparison: a forecast alone cannot run a signal.
- **Checkpoints chosen:** hybrid 300–400k; live 300k / 500k / 600k (flat curve); forecast 300k.
- **Safety:** at most 1 teleport per day for any controller (fixed-time has the same). Throughput
  equals actuated (41.2k vehicles per day). The safety layer adjusts about 2,300 (hybrid) to 2,500
  (live) of 17,300 decisions per day, almost all "switch requested before the pedestrian/minimum
  green". Fallback to actuated: about 30 decisions per day, during camera dropouts.

**Caveat.** The checkpoints were chosen on these same val days, so these numbers are slightly
optimistic. The unbiased comparison is on the 14 held-out test days in Phase 5.

## Evaluation (Phase 5, Riyadh layout)

**Setup.** The frozen Phase 4 agents (`<variant>_s<seed>_rd600_best`) and both baselines run on the
**14 held-out test days**, which were never used for training or checkpoint selection. There are
three scenarios, and every controller sees the same days, incidents and camera conditions in each
one (hard rule 5):

| Scenario | What changes | Who knows about it |
|---|---|---|
| normal | nothing | – |
| heavy | recurring peaks x1.15 (same boost as the heavy training episodes) | known: fixed-time is re-timed (Webster on the boosted profile) |
| event | stadium/concert-type surge, inbound then outbound, main approach rotated N/E/S/W over the days | **unannounced**: only in the routes; forecaster, Webster and agents do not know |

That makes 462 full-day runs: 3 scenarios x 14 days x (2 baselines + 3 variants x 3 seeds). RL
values are averaged over the 3 seeds. Paired differences are taken day by day, with a bootstrap 95%
CI over days. Data: `results/phase5/days.csv`, `paired.csv`, `onsets.csv`, `events.csv`,
`incidents.csv`, `modes.csv`. All tables: `report_tables.md`. Figures: `plots/`.

### Main results

Average wait per vehicle (s), mean over the 14 test days, with the sd over seeds in brackets:

| Controller | Normal | Heavy | Unannounced events |
|---|---|---|---|
| Fixed-time | 45.4 | 69.2 | 71.9 |
| Actuated | 37.0 | 51.3 | 52.3 |
| RL live-only | 35.9 (0.6) | 49.6 (0.7) | 52.3 (0.3) |
| RL forecast-only | 53.3 (2.6) | 74.6 (5.1) | 79.5 (3.2) |
| **RL hybrid** | **34.9** (0.4) | **49.0** (0.2) | **51.0** (0.5) |

Paired differences over all 42 scenario-days (negative = A better):

| A − B | Avg wait (s) | Worst single wait (s) | Wait at peak onsets (s) | A better on |
|---|---|---|---|---|
| Hybrid − actuated | **−1.9** [−2.6, −1.2] (−4.0%) | **−26** [−42, −11] | −0.4 [−0.9, +0.1] | 32/42 days |
| Live − actuated | −0.9 [−1.5, −0.3] (−1.9%) | +1 [−13, +15] | −0.3 [−0.8, +0.2] | 24/42 days |
| Hybrid − live | **−1.0** [−1.4, −0.6] (−2.1%) | **−27** [−38, −15] | −0.1 [−0.3, +0.1] | 37/42 days, 3/3 seeds |
| Actuated − fixed | −15.3 [−18.8, −12.2] (−24.7%) | −235 | −8.3 | 42/42 days |

What this shows:
- **The hybrid agent is the best controller in all three scenarios.** It beats actuated by 4–5.5% on
  normal and heavy days and by 2.5% on event days. It also beats the live-only agent, with every seed
  agreeing. So the forecast and trust inputs add value on top of the camera.
- **Most of the gain is on busy weekdays.** On normal weekdays the average wait is 42.3 s with
  actuated and 36.8 s with hybrid (−13%). Ramadan and weekend days are lighter, and there the RL
  agents and actuated are within about 1 s.
- **The hybrid agent cuts the longest waits.** Its worst single wait per day is 26 s lower than
  actuated's (−6%). Live-only does not improve on actuated here. With split phasing a road waits
  while three others are served, so fewer very long waits means fewer drivers stuck through a whole
  cycle.
- **At recurring peak onsets there is no clear gain.** Hybrid vs actuated is −0.4 s, and the CI
  includes 0. Hybrid vs live is −0.1 s. The original hypothesis, that the forecast lets the agent
  act *before* recurring congestion, is **not confirmed** on this intersection. Actuated already
  handles the build-up of a recurring peak well. The forecast helps later: during long busy periods
  and when something unusual happens (next point).
- **Unannounced events:** during the event windows (start to end + 30 min), hybrid beats actuated by
  3.5 s [−5.0, −2.0] (21 of 28 windows). Live-only ties actuated (−0.3 s). The trust gate notices the
  events: the hybrid agent's mean trust is 0.82 over the whole day but 0.56 during event windows
  (below 0.5 for 31% of decisions there, against 15% over the day). See
  `plots/event_day_2026-02-10.png`.
- **Forecast-only is 47% worse than actuated.** A forecast of inflow alone cannot run a signal: it
  cannot see when a queue has been served.
- **Fixed-time vs actuated:** actuated is 25% better and wins on every day, as in Phase 1. Under
  heavy demand and events fixed-time falls far behind (69–72 s).

### Incidents (141 incidents over the 3 scenarios, RL seed-averaged)

| Incident type (n) | Recovery (s): actuated / live / hybrid | Wait on affected approach (s): actuated / live / hybrid |
|---|---|---|
| Stalled vehicle (69) | 178 / 140 / **74** | 45.4 / 45.0 / **42.3** |
| Lane closure (24) | 344 / 335 / **334** | 54.7 / 55.1 / **51.2** |
| Demand surge (48) | **983** / 1049 / 1005 | **81.0** / 86.3 / 82.0 |

Recovery is the time after the incident ends until the approach queue (5-min smoothed) is back to
its pre-incident level; an incident not recovered within 1 h counts as 1 h.
- **Stalled vehicles: hybrid recovers much faster** (74 s vs 178 s for actuated). **Lane closures:**
  the RL agents are slightly faster than actuated, and hybrid and live-only tie. In both cases the
  affected approach waits less under hybrid.
- **For demand surges, actuated is slightly better.** Per incident, hybrid vs actuated recovery is
  −45 s [−115, +14], which is not significant. Hybrid vs live-only is −47 s [−88, −9], which is.
- **Green share is about the same for all controllers.** The affected approach gets 22–25% of the
  time in green. With split phasing every road gets one green per cycle, so the gain comes from
  better timing, not from starving the other roads.

### Safety and robustness

- **Throughput** of actuated, live-only and hybrid is the same within 0.1% (hybrid is marginally
  the highest), so the RL gain does not come from holding cars outside the network. Fixed-time and
  forecast-only finish 0.2–0.7% fewer vehicles on heavy and event days.
- **Teleports** are rare for every controller. Hybrid has 0 / 0.14 / 0.02 per day (normal / heavy /
  event); actuated has 0.14 / 0.14 / 0.
- **The safety layer** adjusts 13–15% of agent decisions. Almost all of these are a switch requested
  before the minimum or pedestrian green ends, and they are logged with their reason.
- **Fallback to actuated** happens for about 110 of 17,280 decisions per day (0.6%), during camera
  dropouts.
- **How the hybrid agent's decisions are labelled** (`modes.csv`), on normal days:
  - "forecast-driven" 80% of decisions;
  - "reactive" 12%;
  - "incident" 8%.

  During unannounced events, incident/reactive rise to 70% and forecast-driven falls to 29%.

**Trust during busy weekday afternoons.** The hybrid agent's trust also drops to about 0.5 during
busy weekday afternoons, with no event. The reason is logged as `zone_saturated`: the queue fills the
camera zone, so the camera cannot count inflow and cannot check the forecast. The trust gate then
caps trust at 0.5, as designed in Phase 3.

**Notes.**
- The event days are re-sampled with the event added. Their expected demand before the event is
  identical to the normal day, but the individual vehicles differ, so queues before the event differ
  by chance. Every controller runs on the same event day, so the comparison stays fair.
- Phase 5 found that the per-approach trip waits (`avg_wait_<A>_s` in `summary.json`) were empty on
  the Riyadh layout for Phases 1, 4 and 5, because the approach was parsed from the edge name. This
  is fixed for new runs: the approach now comes from the vehicle id. The Phase 5 analysis re-derives
  the approach from the id, so it is not affected. No headline metric used that column.

## Explainability dashboard (Phase 5b)

```powershell
streamlit run src/dashboard/app.py                              # http://localhost:8501 (local only)
python scripts/prepare_dashboard.py --config configs/dashboard.yaml [--all]   # optional: build caches up front
python scripts/live_run.py --model hybrid_s1_rd600_best --day 2026-02-10 --begin 17:00 --end 19:30 --speed 10 [--gui]
python scripts/analyze_sensitivity.py --config configs/dashboard.yaml        # results/phase5b/
```

Settings live in `configs/dashboard.yaml`: scenarios, cache folder, the sensitivity reference, and live
defaults. `.streamlit/config.toml` binds the server to localhost, because the Live page can start
simulation processes.

### Pages

| Page | What it shows |
|---|---|
| Day replay | Pick scenario, day and agent. Shows per-road queue or longest wait against a comparison controller, incident and event shading, and the agent's mode per minute. A time slider and jump buttons (switch, override, fallback, mode change, big model-test change) select one decision. Next to the charts is its explanation card. |
| Compare controllers | Same day, any set of controllers. Shows the summary metrics table, per-road queue or wait, and peak queue and recovery per incident. |
| Trust & fallback | Per-road forecast trust with the logged reason on hover. Also: share of decisions by trust reason, mode shares, fallback periods with the camera fault that started them, and safety overrides by reason. |
| Live | Start a paced run (1–60× real time, optionally with sumo-gui). Watch each decision and its explanation every second. A Stop button ends the run. |
| Phase 5 results | The Phase 5 plots and tables, unchanged. |

### How a decision is explained (hard rule 6)

`src/explain/text.py` turns one logged decision record into short fact sentences. Each sentence is a
fixed template filled with numbers from the record, or with the config limit that the record names,
for example "the pedestrian minimum is 19 s". The card answers five questions:

- **Decision:** did the agent keep or end the green? It also shows P(keep) and P(next).
- **Safety layer:** did it override the agent, and which limit applied?
- **Control:** is the agent or actuated fallback in charge? For fallback, the logged camera fault is
  given.
- **Mode:** why this mode? It names trust against the 0.70 threshold, the lowest road and its trust
  reason, or the flagged lanes.
- **Situation:** the longest red, the largest camera queue, and the longest true wait. The true wait is
  marked as a simulator value that the agent does not see.

A per-road table under the card shows these logged values for each road:
- signal state;
- camera queue;
- camera lanes OK;
- true longest wait;
- observed flow and forecast flow (+5 and +15 min);
- trust and its reason.

A test checks that every number in every sentence is present in the record or in the config value
it cites.

The card never says *why* the network preferred an action. That is measured separately.

### Sensitivity test ("what mattered", a model test, not a reason)

How the test works:
1. For each logged state, the saved policy is re-run with one input group set to its *typical value*.
   - The input groups are: each road's camera inputs, the forecast, trust, the signal timers, and the
     calendar.
   - A typical value is the median of that input over the agent's own logged states on the 14 normal
     test days (seed 1, every 10th decision).
2. The dashboard shows how P(next) changes.

Two checks back it up:
- Re-running the policy on the logged state, which is rounded to 4 decimals, reproduces the logged
  probabilities to within 0.002.
- Groups are tested one at a time, so the changes do not add up.

**What it shows for the hybrid agent.** These figures cover all 126 hybrid run-days (3 seeds ×
3 scenarios × 14 days), agent decisions during a green only (`results/phase5b/sensitivity_summary.csv`).

| Input group set to typical | Mean \|ΔP(next)\| | Choice flips (all decisions) | Choice flips (event windows) |
|---|---|---|---|
| Signal timers (time in green, red times) | 0.32 | 33% | 18% |
| One road's camera inputs (N / E / S / W) | 0.02–0.05 | 2–4% | 8–13% |
| Forecast | 0.009 | 0.6% | 1.6% |
| Calendar | 0.008 | 0.4% | 0.5% |
| Trust | 0.001 | 0.1% | 0.3% |

Most of the agent's choices follow the signal timers: how long the current green has run and how
long the other roads have been red. Its own road's camera queue comes next.

During unannounced events, the camera inputs matter about three times more. In one decision in
eight, a single road's camera input flips the choice.

The forecast and trust inputs, *changed on their own*, rarely flip a decision. This does not prove
they are useless. Hybrid still beats live-only by 1.0 s on 37 of 42 days with all 3 seeds. That
benefit could come from:
- small shifts in timing that don't flip a decision;
- interactions between groups;
- training with these inputs, rather than the inputs at decision time.

The direct test would be an ablation: run the hybrid agent for whole days with the forecast inputs
frozen at typical values, and compare waits. That has not been done yet.

### Forecast ablation: does the agent's forecast input change its results?

```powershell
python scripts/run_ablation.py     --config configs/ablation_forecast.yaml   # 252 day runs, ~3.7 h on 12 workers
python scripts/analyze_ablation.py --config configs/ablation_forecast.yaml   # results/phase5b/ablation_*
```

**Setup.** The frozen hybrid agents (3 seeds) ran the 42 Phase 5 test days again. Only the forecast
inputs they see were replaced (`src/eval/ablation.py`). The trust gate still checks the real forecast,
so trust, modes, fallback and the safety layer are as in Phase 5.

There are two versions:
- **Profile:** the historical mean for this day type and time of day (the Phase 3 profile, built from
  train days only). The agent keeps the usual daily pattern but loses everything the forecaster knows
  about *today*. The values stay realistic.
- **Constant:** one value per road all day. This removes all forecast information. The agent sees
  values it never saw at that time of day in training, so some of the change can come from that alone.

**Average wait** (s). Mean over 14 days; sd over 3 seeds in brackets.

| Controller | normal | heavy | event |
|---|---|---|---|
| Actuated | 37.0 | 51.3 | 52.3 |
| RL live-only | 35.9 (0.60) | 49.6 (0.73) | 52.3 (0.27) |
| RL hybrid (real forecast) | 34.9 (0.40) | 49.0 (0.24) | 51.0 (0.52) |
| Hybrid, forecast = profile | 35.2 (0.14) | 48.6 (0.21) | 51.0 (0.39) |
| Hybrid, forecast = constant | 35.4 (0.37) | 49.3 (1.11) | 51.4 (1.57) |

**Paired over all 42 days** (A − B in seconds, 95% bootstrap CI; negative means A is better):

| Comparison | Avg wait | Worst wait | Event windows (32) |
|---|---|---|---|
| Hybrid − profile | +0.06 [−0.25, +0.42], 21/42 days | −8.6 [−16.6, −1.2], 3/3 seeds | −1.1 [−2.8, +0.4] |
| Hybrid − constant | −0.39 [−0.66, −0.11], 33/42 days | −1.3 [−11.0, +8.2] | −1.3 [−2.8, +0.2] |
| Profile − live-only | −1.04 [−1.50, −0.63], 34/42 days | −18.0 [−27.8, −8.4] | −2.0 [−4.0, −0.3] |
| Constant − live-only | −0.59 [−0.90, −0.27], 32/42 days | −25.3 [−33.7, −16.8] | −1.8 [−3.3, −0.4] |

Peak-onset waits do not differ between any of these (all CIs include 0).

**What this shows.**

The 1.0 s that hybrid gains over live-only splits like this:

1. **About 0.6 s does not come from forecast information at all.** The hybrid network still beats
   live-only with no forecast information (constant). The gain therefore comes from the network itself:
   it was trained with more inputs, so behaviour cloning and RL followed a different path. It may also
   come from the trust inputs, which stay live.
2. **At most about 0.4 s comes from the forecast inputs.** This is hybrid versus constant. Part of it
   may be the out-of-distribution effect of constant values.
3. **The usual daily pattern provides all of that 0.4 s.** With the profile in place of the real
   forecast, the average wait is unchanged (+0.06 s, CI [−0.25, +0.42]). What the XGBoost forecaster
   adds beyond the profile in accuracy (Phase 3: MAE 78 vs 91 veh/h) does **not** improve the agent's
   average wait.

There are weaker hints that the real forecast helps at the extremes:
- Worst waits are 8.6 s shorter than with the profile, on all 3 seeds. But the constant version does
  just as well as the real forecast here, so this signal is not consistent.
- Event-window waits are about 1 s shorter than with either replacement, but both CIs include 0.

**Bottom line for the hypothesis.** In this setup, the forecast information that would let the agent
"act before congestion" is not shown to reduce waiting. The agent mostly uses what the time of day
already implies. This matches the sensitivity test, where forecast inputs alone flip 0.6% of decisions.

Two parts of the hypothesis remain open. The real forecast's deviations from the usual pattern are
small, typically 5–15% (see the profile check in `src/eval/ablation.py`), and a single intersection
re-decides every 5 s, so it can respond late without much cost.

Forecasts are more likely to pay off in two cases:
- where acting late costs more: coordinating several signals;
- where the forecast drives slower decisions, such as plan or max-green selection before a peak.

### Tuned actuated baseline: is the RL agent better than a well-tuned actuated controller?

```
python scripts/tune_actuated.py --config configs/tuned_actuated.yaml   # 420 val + 42 test runs, resumable
```

The Phase 4–5 comparisons used SUMO's actuated control with its default timing. A fair benchmark
tunes it, the same way the RL checkpoints were chosen:
1. **Validation.** Grid search over 7 val days, using the same days, incidents and selection metric
   (avg wait) as the RL checkpoint selection. The grid has 60 settings:
   - min green 19 / 22 / 25 / 28 s;
   - max green 35 / 42 / 50 s;
   - max gap 1 / 1.5 / 2 / 3 / 4 s.

   The safety validator checks every setting (pedestrian minimum, max red ≤ 180 s). The timing is
   changed at run time through TraCI (`ActuatedTiming` in `src/baselines/actuated.py`). The network
   files are not changed, and the RL agent's fallback keeps the default timing.
2. **Test.** The best setting runs once on the 42 Phase 5 test days. Everything is paired by day,
   with bootstrap CIs.

**Best setting:** min green 19 s, max green 50 s, max gap 1.5 s (the default is 19 / 50 / 3).
- Min green and max green are at their safety limits: 19 s is the pedestrian minimum, and 50 s is
  the largest max green that keeps max red ≤ 180 s.
- Max gap 1.5 s is a real optimum: 1 s and 2 s are both worse.
- A short gap ends a green as soon as the queue has cleared, so less green is wasted on an empty
  approach.

**Average wait (s)**, mean over the 14 test days per scenario; RL rows are the mean of 3 seeds:

| Controller | Normal | Heavy | Event |
|---|---|---|---|
| Actuated (default) | 37.0 | 51.3 | 52.3 |
| **Actuated (tuned)** | **33.6** | **46.2** | **48.4** |
| RL live-only | 35.9 | 49.6 | 52.3 |
| RL hybrid | 34.9 | 49.0 | 51.0 |

**Paired over all 42 days** (negative = first controller better):

| Comparison | Avg wait (s) | Worst wait (s) | Peak-onset wait (s) |
|---|---|---|---|
| Tuned − default actuated | −4.1 [−5.0, −3.4], 42/42 days | +4 [−16, +24] | −2.9 [−3.4, −2.4] |
| RL hybrid − tuned | +2.3 [+1.7, +2.9], hybrid better on 3/42 days | **−30 [−44, −16]**, hybrid better on 29/42 days | +2.5 [+2.2, +2.8] |
| RL live-only − tuned | +3.2 [+2.7, +3.9] | −3 [−21, +15] | +2.6 [+2.3, +2.9] |

In the unannounced-event windows, tuned actuated has a 7.5 s lower wait than default actuated, and
3.6 s lower than hybrid. Full tables: `results/phase5b/tuned_actuated/tuned_report.md`.

**What this means.**
- **A tuned actuated controller beats both RL agents on average wait.** It is 2.3 s better than
  hybrid (about 6%), with only one parameter changed from the default. The RL agent's earlier lead
  (−1.9 s vs default actuated) came from a weak baseline.
- **The hybrid agent's remaining advantage is fairness.** Its worst wait per day is 30 s shorter
  than tuned actuated's (CI excludes 0, better on 29/42 days). On event days, tuned actuated has the
  longest worst waits of all controllers (521 s). Its short gap cuts greens early, which helps on
  average but can starve a lane.
- **Why the agent loses on average.**
  - It was warm-started by cloning *default* actuated (gap 3 s), then fine-tuned. In the Phase 5
    behaviour analysis, it keeps a green about 25 s even on near-empty roads.
  - A plausible next step, not run yet: clone the *tuned* actuated controller, then fine-tune. A
    reward term for worst waits could keep the fairness benefit.
- **For the project write-up:** state both results. A tuned actuated controller is the right
  baseline. The RL agent trades about 2 s of average wait for about 30 s lower worst waits.

The first grid (max gap 2 / 3 / 4) chose gap 2, at the edge of that grid, so the grid was extended
to smaller gaps. Its report is kept as `tuned_report_grid1.md`, and its test runs were moved to
`<scenario>/actuated_tuned__actuated_min19_max50_gap2/`.

## Real camera pipeline (Phase 6)

![CV demo: night approach with a queue at the stop line](results/phase6/demo_MVI_40772.gif)

Phases 2–5 used a *simulated* camera with placeholder error rates. Phase 6 builds the real pipeline
on real traffic video:

**video → YOLO + ByteTrack → the same frozen `LaneObservation` format**

It measures the pipeline's errors and puts the measured values into the camera noise model.

**Data.** [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac) (Wen et al., CVIU 2020;
CC BY-NC-SA, research use) has fixed cameras over Beijing roads and intersections at 25 fps, with
labelled boxes.
- **Source.** The official XML annotations could not be downloaded (Google Drive quota). The frames
  and per-frame boxes come from a Zenodo copy, fetched by HTTP range requests: only 15 sequences,
  1.6 GB.
- **Ground-truth tracks.** That copy has no track ids. They are rebuilt by IoU-linking each frame's
  boxes; a test checks this on synthetic tracks with dropped boxes.
- **Splits.**
  - Dev, for choosing settings (5 sequences, UA-DETRAC train split): day, night, rain, expressway,
    congested.
  - Eval, for final numbers (10 sequences, val split, 14,410 frames, 55,057 labelled boxes in the
    zones): signal approaches with queues by day (MVI_4071x, 39361, 39501), at night (MVI_4077x,
    with a visible stop line), and in rain (MVI_4089x).

**Camera zones** (`configs/phase6_zones.yaml`, drawn with `scripts/check_zones.py`)
- **Shape.** Each zone is a lane-aligned quadrilateral: the stop-line edge, the far edge, the number
  of lanes, and an estimated width and length (±25%, from lane markings).
- **Coordinates.** A homography maps pixels to road metres, so counts, queues, speeds (m/s) and flows
  have the same meaning as in SUMO.
- **Labelled area.** Zones stay inside the labelled part of each view; UA-DETRAC leaves far and
  parked vehicles unlabelled. In four views the stop line was moved 2–5 m inward, because the ground
  truth stops 0–1.7 m before the original line. This check used ground truth only, never CV results.

**Pipeline** (`src/vision/`)
- **Detection.** COCO-pretrained YOLO with no fine-tuning (the realistic starting point for a new
  Riyadh camera), at 960 px. Cars, buses and trucks are kept.
- **Suppression is class-agnostic.** With Ultralytics' default per-class suppression, a van often got
  both a "car" and a "truck" box, which became two tracks.
- **Tracking.** ByteTrack, with `configs/bytetrack.yaml` at the defaults.
- **Observer** (`src/vision/observer.py`). Turns tracks into `LaneObservation`s using the Phase 2
  rules:
  - **Halted:** speed over the last 1 s is below the halt speed.
  - **Flows:** `flow_out` is a stop-line crossing. `flow_in` is an entry over the far edge; a new id
    that appears mid-zone after an id switch is not a new car.
  - **Flags:** use green seconds, so they need the signal state. UA-DETRAC has no signal data, so the
    flags are not measured here.
  - **Confidence:** the mean detector score in the lane.
- **Interface.** `VideoObservationSource` serves these through the frozen `ObservationSource`
  interface, with the same 1 s latency as the simulated camera.
- **Same code on both sides.** The observer runs on ground-truth tracks too, so CV errors compare like
  with like.

**Detector choice on dev** (rule fixed in advance: lowest vehicle-count error among real-time models,
then the CV halt speed with the lowest queue error):

| Model | Recall | Precision | Count MAE / lane | Queue MAE | fps (RTX 3060) |
|---|---|---|---|---|---|
| **YOLO11n** | 0.95 | 0.91 | **0.197** | 0.175 | 78 |
| YOLO11s | 0.93 | 0.95 | 0.207 | 0.185 | 71 |
| YOLO11m | 0.88 | 0.97 | 0.254 | 0.190 | 42 |
| YOLO26n | 0.87 | 0.97 | 0.266 | 0.202 | 78 |
| YOLO26s | 0.90 | 0.98 | 0.235 | 0.182 | 70 |
| YOLO26m | 0.88 | 0.96 | 0.240 | 0.187 | 42 |

- **Chosen: YOLO11n.** The smallest model counts best here because it misses the fewest vehicles;
  the larger models are more precise but drop more small and occluded cars.
- **CV halt speed: 0.25 m/s.** The simulator rule uses 0.1 m/s, but box jitter makes parked cars
  "move" by a few cm/s.
- **Runner-up: YOLO11s.** It is close (0.207) and better on flows. It was not chosen, because the rule
  was fixed in advance.

**Held-out results** (eval sequences, YOLO11n, every second of video):

| Measure | Value |
|---|---|
| Detection recall / precision in the zones | 0.92 / 0.97 |
| Vehicle count error per lane (MAE) | 0.16 vehicles (bias −0.07) |
| Queue error per lane (MAE) | 0.24 vehicles |
| Mean-speed error per lane | 0.38 m/s; per-vehicle relative speed error SD 5% |
| Stop-line crossings found | 97%; phantom crossings 14 per lane-hour; sequence-level count error 3.5% |
| Zone entries found | 92%; sequence-level count error 22% (id switches near the far edge) |
| Id switches per tracked vehicle | 0.16 |
| Speed | 77 fps (3× real time) |

**What the errors look like** (`results/phase6/plots/`)
- **Distance.** Away from dense queues, detection is about 99% within 30 m of the stop line in every
  condition. It drops to about 0.4 beyond 50 m, because far cars are only a few pixels tall.
- **Dense queues.** Detection also drops in dense day queues (MVI_40714: 47–82% at 10–40 m), because
  cars hide cars. The noise model only has occlusion behind buses and vans, so it does not include
  this. Long queues are undercounted by the real camera.
- **Night and rain** are not worse than day at the same distances (factor 1.04–1.05). The night views
  are lit streets.
- **Confidence works as a warning.** The pipeline's own confidence tracks its error: count error is
  0.85 vehicles at confidence ≤ 0.5 and below 0.05 above 0.8 (Spearman −0.28). The fallback rule
  "low confidence → actuated" therefore has a real signal behind it.

**Calibrated noise model** (`scripts/calibrate_cv.py` → `configs/observation_cv.yaml`; fitted on the
day eval sequences; full table in `results/phase6/calibration.md`):

| Parameter | Placeholder | Measured |
|---|---|---|
| detection at the stop line / at the zone's far end | 0.98 / 0.85 | 1.00 / 0.62 |
| hidden behind a bus/van/truck | 0.35 | 0.33 |
| phantom vehicles per lane per observation | 0.02 | 0.048 (upper bound) |
| per-vehicle speed error (SD, relative) | 10% | 5.3% |
| zone entries / stop-line crossings found | (= detection at zone ends) | 0.87 / 0.96 |
| phantom flow events per true event, entries / crossings | 0 (fixed 0.01 per observation) | 0.20 / 0.065 |

**Notes on the fit.**
- **Phantom flows.** These come from tracking real cars, so they scale with traffic. The noise model
  got two optional parameters for this, plus measured flow recall. The defaults keep the Phase 2
  behaviour and random stream, so Phase 2–5 results are unchanged.
- **Not measurable on UA-DETRAC,** so these keep their placeholders: frame dropouts, outages, dust,
  glare, and incident-flag errors.
- **Far-end detection.** The UA-DETRAC zones are 30–60 m long and the simulator's zone is 100 m. The
  far-end value is therefore fitted on the zone fraction: what a camera sees at the end of the zone
  it was set up for. A straight line in metres, extrapolated to 100 m, would give 0.18.

**The simulated camera, re-run with the calibrated noise.** This is the Phase 2 camera evaluation
(`configs/phase6_obs_eval.yaml`, `results/phase6/obs_eval/`): the same 41 train days, seed and
actuated controller.

| Simulated camera vs SUMO truth | Placeholder noise | Calibrated noise |
|---|---|---|
| vehicle count error per lane (MAE / bias) | 0.17 / −0.13 | 0.27 / −0.19 |
| queue error per lane (MAE / bias) | 0.12 / −0.10 | 0.16 / −0.15 |
| mean-speed error (m/s) | 0.36 | 0.37 |
| 15-min inflow error (WAPE, the trust gate's input) | 12.2% | 7.1% |
| stop-line flow error (WAPE) | 4.2% | 3.3% |
| blocked / stopped flag recall vs the rules | 0.89 / 0.95 | 0.97 / 0.93 |
| incidents detected in the zone / median delay | 99% / 82 s | 100% / 82 s |

- **The calibrated camera undercounts more.** Its far-zone detection is weaker (0.62 vs 0.85), so
  vehicles are missed at the back of the 100 m zone.
- **Its inflow error is lower.** Measured flow recall is higher than the placeholder's
  detection-at-zone-end rule assumed, and the phantom entries partly cancel the misses over 15
  minutes.
- **Incident detection is unchanged.** It relies on the stop-line area, where detection is about
  100%.

**The frozen RL agents with the calibrated camera** (`configs/phase6_rl_cv_noise.yaml`,
`results/phase6/rl_cv_noise_report.md`). This is an evaluation only, with no retraining. The Phase 4
agents (3 seeds per variant) were trained with the placeholder noise. Here they drive the 14 normal
test days with the calibrated camera. Days, seeds and incidents are the same as in Phase 5.

| Controller (normal test days) | Placeholder camera | Calibrated camera |
|---|---|---|
| RL hybrid | 34.9 s | 35.6 s |
| RL live | 35.9 s | 36.3 s |
| RL forecast-only | 53.3 s | 50.1 s |
| Actuated, default timing (no camera) | 37.0 s | 37.0 s |
| Actuated, tuned timing (no camera) | 33.6 s | 33.6 s |

Paired over days, with 95% bootstrap CIs:
- **Hybrid** gets 0.7 s worse with the calibrated camera [+0.3, +1.2].
  - It still beats default actuated by 1.3 s [−2.6, −0.3], better on 9/14 days.
  - It is still 2.1 s behind tuned actuated [+1.5, +2.5].
- **Live** gets 0.5 s worse [+0.2, +0.9].
- **Fallback and safety overrides** are unchanged: 0.6% fallback and 13–15% overrides with both
  cameras.

So the agents tolerate the real detector's error profile: a small, measurable cost and no breakdown.
They were never trained on it. Fine-tuning on the calibrated noise is the obvious fix, but it is not
done here: Phase 6 scope was no RL retraining.

## RL v2: clone tuned actuated, train with the calibrated camera

v1 (Phase 4) cloned the *default* actuated controller and trained with the placeholder camera. v2
makes two changes and keeps everything else the same:
- It clones **tuned actuated** (min 19 / max 50 / gap 1.5 s).
- It trains with the **calibrated camera** (`configs/observation_cv.yaml`).

The method and budget match Phase 4:
- 400 demonstration episodes, behaviour cloning, a 200k-step critic warm-up, and PPO fine-tuning to
  600k steps in total.
- Checkpoints are picked on the 7 val days.
- 3 seeds for each of the live and hybrid variants.

The safety layer, reward, observation format and action space are unchanged. The harness's own
actuated program uses the tuned timing too. It runs the warm-up, the demonstrations and the fallback
(hard rule 2), so the fallback is the stronger controller.

Evaluation: the same 42 test days, seeds and incidents as Phase 5. v1 was also re-run with the
calibrated camera on the heavy and event days, so v2 can be compared camera-for-camera. Full tables:
`results/rl_v2/v2_report.md`.

| Average wait (s) | normal | heavy | event | all 42 days |
|---|---|---|---|---|
| Actuated, default | 37.0 | 51.3 | 52.3 | 46.8 |
| **Actuated, tuned** | **33.6** | **46.2** | **48.4** | **42.7** |
| v1 live (calibrated camera) | 36.3 | 50.7 | 53.2 | 46.8 |
| v1 hybrid (calibrated camera) | 35.6 | 48.9 | 51.6 | 45.4 |
| v2 live | 35.4 | 48.4 | 51.0 | 44.9 |
| v2 hybrid | 35.5 | 49.6 | 51.4 | 45.5 |

Paired over the 42 days (seed means, 95% bootstrap CIs; negative = first is better):

| | avg wait (s) | worst wait (s) | first better on |
|---|---|---|---|
| v2 live − tuned actuated | +2.20 [+1.90, +2.50] | −21.4 [−37.9, −5.5] | 2/42 days (avg wait) |
| v2 hybrid − tuned actuated | +2.78 [+2.27, +3.32] | −0.0 [−19.4, +19.5] | 3/42 |
| v2 live − v1 live (same camera) | −1.83 [−2.52, −1.27] | −22.3 [−39.0, −4.8] | 41/42 |
| v2 hybrid − v1 hybrid (same camera) | +0.11 [−0.20, +0.43] | +25.9 [+6.5, +48.9] | 21/42 |
| v2 hybrid − v2 live | +0.57 [+0.23, +0.95] | +21.4 [+9.7, +34.3] | 14/42 |

Fallback stays at 0.7% for every agent, and safety overrides at 13–15%.

- **v2 does not beat tuned actuated on average wait.** It is 2.2–2.8 s worse and better on only
  2–3 of 42 days. In event windows it is 3.8–5.8 s worse.
- **v2 live is a real improvement over v1 live:** 1.8 s better on 41/42 days. It keeps the
  worst-wait advantage: 21 s lower than tuned actuated.
- **v2 hybrid did not improve.** It is now 0.6 s worse than v2 live and lost v1 hybrid's worst-wait
  lead. The forecast inputs do not help in v2. This fits the Phase 5b ablation: today's forecast
  adds about 0.
- **Why the clone loses to its teacher.** On the val days the agents get *worse* the longer PPO
  fine-tunes:

  | Variant | 300k | 400k | 500k | 600k | Tuned actuated |
  |---|---|---|---|---|---|
  | live | 37.0 s | 36.8 s | 38.5 s | 40.8 s | 34.5 s |
  | hybrid | 37.1 s | 37.6 s | 37.9 s | 38.7 s | 34.5 s |

  The cloned policy before any PPO (`*_v2_bconly`, scored on the same val days afterwards,
  `results/rl_v2/eval_val_*_bconly.csv`) is already **36.5 s for both variants: 2 s worse than its
  teacher**, although it copies 93–96% of the teacher's decisions. So the gap comes from cloning, and
  PPO fine-tuning does not close it (and makes it worse after ~400k steps).
- **Likely cause (not yet tested):** tuned actuated ends a green as soon as the stop-line loop sees
  a 1.5 s gap. It checks every second. The agent decides only every 5 s (`decision_interval_s`), and
  its camera features have no "time since the last vehicle crossed" signal. So it ends greens a
  few seconds late. With four greens per cycle, that cost adds up. Testing this would mean changing
  the decision interval or the observation, which needs the owner's OK (hard rule 3).

## Decide-fast probe: is the 5 s decision interval the bottleneck?

Owner-approved test (2026-12-04). Tuned actuated's own gap-out rule (min 19 / max 50 /
gap 1.5 s, `src/baselines/gap_out.py`) is run **through the agent's harness**: same camera, safety layer,
fallback and decision path as the RL agent, only the decision rule is fixed. The decision interval
(1 / 2 / 5 s) and the information source vary. 7 val days, paired against SUMO's tuned actuated
(`configs/probe_decision_interval.yaml`, report `results/probe_interval/probe_report.md`).

| Information the gap rule uses | every 1 s | every 2 s | every 5 s |
|---|---|---|---|
| SUMO's actuated detectors (`actdet`, ground truth) | −0.09 [−0.53, +0.53] | +1.81 [+0.72, +3.44] | +8.14 [+6.28, +10.95] |
| Camera virtual detector (`camgap`, calibrated noise) | +2.34 [+1.08, +3.96] | +4.01 [+2.82, +5.60] | +12.43 [+10.05, +15.42] |
| Camera "zone empty" (`zone`) | +7.53 [+5.38, +9.93] | +15.06 [+11.40, +19.76] | +24.72 [+19.79, +30.68] |

Avg wait vs tuned actuated (34.54 s), in s, with the 95% CI. For reference, the v2 clone is +2.00 and
default actuated is +3.99.

- **The harness itself costs nothing.** At 1 s with the same detector, the rule matches SUMO's tuned
  actuated (34.45 vs 34.54 s).
- **The 5 s interval costs ~8 s of average wait** even for the perfect rule, and 2 s still costs 1.8 s. So v2's
  2 s gap to its teacher is explained by the decision interval, not by RL.
- **Camera virtual detector** (`LaneObservation.gap_s`, optional field, owner OK under rule 3): the
  camera reports the seconds since a vehicle was last *present* on SUMO's actuated-detector line
  (~3 m before the end of the turn bays, ~40 m from the stop line), with the calibrated detection
  probability at that distance (~0.85) and its own random stream. It agrees with the loop 89% of the
  time. With it, the rule is 2.3 s behind the loop-based rule (missed detections make gaps look
  longer than they are) but still 1.7 s better than default actuated. Watching only whether the
  camera zone is empty is much worse.
- Consequence: **RL v3** decides every 1 s (`configs/rl_fast.yaml`), with and without the gap block.

```powershell
python scripts/probe_decision_interval.py [--report-only]
```

## RL v3: decide every second

Same recipe as v2 (clone tuned actuated, calibrated camera, 200k critic warm-up, PPO to 600k steps,
selection on the 7 val days, 3 seeds, 42 test days). The differences: decisions and camera frames
every **1 s** (`configs/rl_fast.yaml`, `configs/observation_cv_fast.yaml`), PPO discount 0.994 / GAE 0.99,
so the horizon in seconds stays about the same, and fallback counts kept at 15 s / 30 s. The selection
also considers the clone before PPO (checkpoint 0). Two variants: `live`, and `live_gap` (+ the camera
virtual detector block). Report: `results/rl_v3/v3_report.md`.

| Avg wait (s), test days | normal | heavy | event | all |
|---|---|---|---|---|
| Actuated (default) | 37.0 | 51.3 | 52.3 | 46.8 |
| Actuated (tuned) | 33.6 | 46.2 | 48.4 | 42.7 |
| v2 live (5 s) | 35.4 | 48.4 | 51.0 | 44.9 |
| v3 live (1 s) | 33.4 | 47.8 | 49.4 | 43.6 |
| v3 live + gap (1 s) | 33.6 | 47.3 | 49.0 | 43.3 |

| Paired over 42 days (s, 95% CI) | avg wait | better on |
|---|---|---|
| v3 live − v2 live | −1.37 [−1.76, −0.92] | 35/42 |
| v3 live − tuned actuated | +0.84 [+0.40, +1.34] (normal −0.15 [−0.37, +0.10]) | 15/42 |
| v3 live + gap − tuned actuated | +0.56 [+0.09, +1.13] | 23/42 |
| v3 live + gap − v3 live | −0.28 [−0.59, +0.03] (event −0.44 [−0.83, −0.06]) | 29/42 |

- **Deciding every second fixes most of the gap.** v3 is 1.4 s better than v2 and ties tuned
  actuated on normal days (11/14 days better). It is still 1–1.7 s behind on heavy and event days.
- **PPO now improves on the clone instead of drifting.** On val the clone scores 37–45 s, and every
  run improves up to 500k–600k steps (33.6–36.8 s; tuned actuated 34.5 s). With 5 s decisions, PPO
  made v2 worse after 400k. The best checkpoint is at the end of the budget, so the agents may still be
  improving at 600k. A longer budget was not tried: it would break hard rule 5 against the earlier agents.
- **The camera gap block helps a little where traffic is heavy** (event days −0.44 s). It costs worst
  wait (+13.6 s [+1.2, +25.9]). The worst-wait lead of v1/v2 over tuned actuated is gone in v3
  (live −5 s, not significant).
- **Safety overrides drop from 14% (v2) to 3–4%.** At 1 s the agent rarely asks for something the
  safety layer has to refuse. Fallback stays at 0.7%.
- **Peak-onset wait: no difference** to tuned actuated (+0.06 [−0.21, +0.35]).

```powershell
bash scripts/run_rl_v3.sh            # demos -> train (live, live_gap x 3 seeds) -> val selection -> 42 test days
python scripts/analyze_rl_v3.py      # -> results/rl_v3/v3_report.md
```
