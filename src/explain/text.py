"""Explanations of single decisions, built ONLY from logged numbers (hard rule 6).

Every sentence is a fixed template filled with values from the decision record (or with the
constants of the safety/fallback config that the record refers to, e.g. "minimum green 20 s").
Each Fact keeps the values it used, so the dashboard can show them and the tests can check that
every number in the text comes from the record or the config.
Nothing here says WHY the network preferred an action; that is only measured by the separate
sensitivity test (src/explain/sensitivity.py), which is labelled as a model test.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.common.config import ExperimentCfg
from src.explain.records import LogLayout, flatten, lane_approach

TRUST_REASON = {
    "normal": "forecast matches the camera",
    "large_residuals": "forecast and camera disagree",
    "zone_saturated": "camera zone full (queue longer than the camera sees)",
    "incident_flag": "incident flagged by the camera",
    "warming_up": "warming up (not enough data yet)",
    "camera_missing": "camera data missing",
    "recovering": "recovering after a drop",
}
STAGE_NAME = {"green": "green", "flash": "flashing green", "yellow": "amber", "all_red": "all-red"}


@dataclass(frozen=True)
class ExplainContext:
    layout: LogLayout
    clearance_s: float                 # flashing green + amber + all-red
    min_green: list[float]             # per phase (includes the pedestrian minimum)
    base_min_green: float              # minimum green without pedestrians
    max_green: list[float]
    max_red_s: float
    min_confidence: float
    enter_after: int
    exit_after: int
    decision_interval_s: int


def context_from_cfg(cfg: ExperimentCfg) -> ExplainContext:
    inter = cfg.intersection
    lay = LogLayout(approaches=list(inter.approaches), phase_names=[p.name for p in inter.phases],
                    norm_count=cfg.rl.state.norm.count, forecast_trust_min=cfg.rl.modes.forecast_trust_min)
    return ExplainContext(
        layout=lay, clearance_s=inter.timing.clearance_s,
        min_green=[inter.min_green_for(p) for p in inter.phases], base_min_green=inter.timing.min_green_s,
        max_green=[inter.max_green_for(p) for p in inter.phases], max_red_s=inter.timing.max_red_s,
        min_confidence=cfg.rl.fallback.min_confidence, enter_after=cfg.rl.fallback.enter_after,
        exit_after=cfg.rl.fallback.exit_after, decision_interval_s=cfg.rl.env.decision_interval_s)


@dataclass
class Fact:
    kind: str                          # decision | safety | control | mode | situation | sensitivity
    text: str
    values: dict[str, float | str] = field(default_factory=dict)


@dataclass
class Explanation:
    t: float
    headline: str
    facts: list[Fact]
    roads: list[dict]                  # one row per road (logged numbers only)


def clock(t: float) -> str:
    s = int(round(t)) % 86400
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def describe_fallback_reason(reason: str | None) -> str | None:
    """'missing: in_S_1,in_S_2' -> readable text (only reformats the logged string)."""
    if not isinstance(reason, str) or not reason:      # None, or NaN from a table
        return None
    kind, _, rest = reason.partition(": ")
    if kind == "missing":
        return f"no camera data for {rest.replace(',', ', ')}"
    if kind == "low_confidence":
        lanes, _, conf = rest.partition(" (min ")
        return f"camera confidence too low on {lanes.replace(',', ', ')} (lowest {conf.rstrip(')')})"
    return reason


def _decision_facts(rec: dict, row: dict, ctx: ExplainContext) -> list[Fact]:
    s = rec.get("safety") or {}
    ph, p = row["phase"], rec.get("phase")
    tip = rec.get("time_in_phase") or 0.0
    pn = row["p_next"]
    probs = {"p_next": round(pn, 2), "p_keep": round(1 - pn, 2)} if _ok(pn) else {}
    prob_txt = f" Agent: P(keep) {1 - pn:.2f}, P(next) {pn:.2f}." if _ok(pn) else ""
    stage = rec.get("stage")
    req = row["request"]
    reason = s.get("reason")
    if stage != "green":
        return [Fact("decision", f"{ph} is ending ({STAGE_NAME.get(stage, stage)}); no change is possible "
                     f"until the next green starts.{prob_txt}", {"phase": ph, "stage": stage, **probs})]
    nxt = row["applied_phase"]
    if not s.get("override"):
        if req == "keep":
            return [Fact("decision", f"The agent kept {ph} green ({tip:.0f} s so far).{prob_txt}",
                         {"phase": ph, "time_in_phase": round(tip), **probs})]
        return [Fact("decision", f"The agent ended {ph} green after {tip:.0f} s; {nxt} is next, after "
                     f"{ctx.clearance_s:.0f} s of flashing green, amber and all-red.{prob_txt}",
                     {"phase": ph, "applied": nxt, "time_in_phase": round(tip),
                      "clearance_s": round(ctx.clearance_s), **probs})]
    # safety override
    vals = {"phase": ph, "time_in_phase": round(tip), "reason": reason, **probs}
    if reason in ("min_green", "pedestrian_min"):
        mg = ctx.min_green[p] if reason == "pedestrian_min" else ctx.base_min_green
        what = "pedestrian minimum" if reason == "pedestrian_min" else "minimum green"
        vals["limit_s"] = round(mg)
        txt = (f"The agent asked to end {ph} green, but the safety layer kept it: {ph} has been green "
               f"{tip:.0f} s and the {what} is {mg:.0f} s.")
    elif reason == "max_green":
        vals["limit_s"] = round(ctx.max_green[p])
        txt = (f"The agent asked to keep {ph} green, but the safety layer ended it: {ph} has been green "
               f"{tip:.0f} s and the maximum green is {ctx.max_green[p]:.0f} s. {nxt} is next.")
    elif reason == "max_red":
        red = {ctx.layout.phase_name(int(k)): v for k, v in (rec.get("red") or {}).items()}
        worst = max(red, key=lambda k: red[k]) if red else None
        vals.update({"limit_s": round(ctx.max_red_s), "worst_red_road": worst,
                     "worst_red_s": round(red.get(worst, 0.0)) if worst else 0})
        txt = (f"The agent asked to keep {ph} green, but the safety layer ended it so that no road waits "
               f"more than {ctx.max_red_s:.0f} s at red (longest red now: {worst} {red.get(worst, 0):.0f} s). "
               f"{nxt} is next.")
    else:
        txt = f"The safety layer replaced the agent's request ({reason}); {nxt} is served."
    return [Fact("safety", txt + prob_txt, vals)]


def _control_fact(rec: dict, ctx: ExplainContext) -> Fact | None:
    why = describe_fallback_reason(rec.get("fallback_reason"))
    if not rec.get("agent_in_control"):
        if why:
            return Fact("control", f"Actuated control is in charge (fallback): {why}.",
                        {"fallback_reason": rec.get("fallback_reason")})
        return Fact("control", "Actuated control is in charge (fallback). The camera is fine at this decision; "
                    f"the agent takes over again after {ctx.exit_after} good decisions in a row, at the start "
                    "of a green.", {"exit_after": ctx.exit_after})
    if why:
        return Fact("control", f"Camera problem at this decision: {why}. The agent stays in charge unless it "
                    f"lasts {ctx.enter_after} decisions in a row.",
                    {"fallback_reason": rec.get("fallback_reason"), "enter_after": ctx.enter_after})
    return None


def _mode_fact(rec: dict, row: dict, ctx: ExplainContext) -> Fact | None:
    mode = rec["mode"]
    tr = row["trust_overall"]
    lay = ctx.layout
    if mode == "fallback":
        return None                                       # covered by the control fact
    if mode == "forecast-driven":
        return Fact("mode", f"Mode forecast-driven: overall forecast trust {tr:.2f} is at least "
                    f"{lay.forecast_trust_min:.2f} and no anomaly is flagged.",
                    {"trust_overall": round(tr, 2), "forecast_trust_min": lay.forecast_trust_min})
    if mode == "incident":
        st = rec.get("state") or {}
        blocked = sorted({k.split(".")[0] for k, v in st.items() if k.endswith(".blocked") and v > 0.5})
        stopped = sorted({k.split(".")[0] for k, v in st.items() if k.endswith(".stopped") and v > 0.5})
        appr = ((rec.get("forecast") or {}).get("trust") or {}).get("approaches") or {}
        anom = [a for a in lay.approaches if (appr.get(a) or {}).get("anomaly")]
        parts = []
        if blocked:
            parts.append("blocked lane on " + ", ".join(blocked))
        if stopped:
            parts.append("stopped vehicle on " + ", ".join(stopped))
        if anom:
            parts.append("trust anomaly on " + ", ".join(f"{a} ({appr[a].get('reason')})" for a in anom))
        return Fact("mode", "Mode incident: " + ("; ".join(parts) if parts else "incident flag set") + ".",
                    {"blocked": ",".join(blocked), "stopped": ",".join(stopped), "anomaly": ",".join(anom)})
    # reactive
    if not _ok(tr):
        return Fact("mode", "Mode reactive: this agent uses camera data only (no forecast input).", {})
    appr = ((rec.get("forecast") or {}).get("trust") or {}).get("approaches") or {}
    low = min(appr, key=lambda a: appr[a].get("trust", 1.0)) if appr else None
    extra = ""
    vals: dict = {"trust_overall": round(tr, 2), "forecast_trust_min": lay.forecast_trust_min}
    if low:
        extra = f" Lowest: {low} {appr[low]['trust']:.2f} ({TRUST_REASON.get(appr[low]['reason'], appr[low]['reason'])})."
        vals.update({"lowest_road": low, "lowest_trust": round(appr[low]["trust"], 2)})
    return Fact("mode", f"Mode reactive: overall forecast trust {tr:.2f} is below "
                f"{lay.forecast_trust_min:.2f}.{extra}", vals)


def road_rows(rec: dict, row: dict, ctx: ExplainContext) -> list[dict]:
    out = []
    green = rec.get("stage") == "green"
    for a in ctx.layout.approaches:
        is_green = green and row["phase"] == a
        out.append({
            "road": a,
            "signal": f"green {rec.get('time_in_phase', 0):.0f} s" if is_green else f"red {row[f'red_{a}']:.0f} s",
            "camera queue (veh)": row[f"cam_queue_{a}"],
            "camera lanes ok": row[f"cam_lanes_{a}"],
            "longest wait, true (s)": row[f"max_wait_{a}"],
            "observed (veh/h)": row[f"observed_vph_{a}"],
            "forecast +5 min (veh/h)": row[f"fc5_vph_{a}"],
            "forecast +15 min (veh/h)": row[f"fc15_vph_{a}"],
            "trust": row[f"trust_{a}"],
            "trust reason": TRUST_REASON.get(row[f"trust_reason_{a}"], row[f"trust_reason_{a}"]),
        })
    return out


def _situation_fact(row: dict, ctx: ExplainContext) -> Fact | None:
    A = ctx.layout.approaches
    parts, vals = [], {}
    reds = {a: row[f"red_{a}"] for a in A if _ok(row[f"red_{a}"]) and row[f"red_{a}"] > 0}
    if reds:
        a = max(reds, key=reds.get)
        parts.append(f"longest red {a} {reds[a]:.0f} s (limit {ctx.max_red_s:.0f} s)")
        vals.update({"longest_red_road": a, "longest_red_s": round(reds[a]), "max_red_s": round(ctx.max_red_s)})
    qs = {a: row[f"cam_queue_{a}"] for a in A if _ok(row[f"cam_queue_{a}"])}
    if qs:
        a = max(qs, key=qs.get)
        parts.append(f"largest camera queue {a} {qs[a]:.0f} veh")
        vals.update({"largest_queue_road": a, "largest_queue_veh": round(qs[a])})
    ws = {a: row[f"max_wait_{a}"] for a in A if _ok(row[f"max_wait_{a}"])}
    if ws:
        a = max(ws, key=ws.get)
        parts.append(f"longest true wait {a} {ws[a]:.0f} s (simulator value, not an agent input)")
        vals.update({"longest_wait_road": a, "longest_wait_s": round(ws[a])})
    if not parts:
        return None
    return Fact("situation", "Now: " + "; ".join(parts) + ".", vals)


def explain(rec: dict, ctx: ExplainContext) -> Explanation:
    """Explanation of one logged decision."""
    row = flatten(rec, ctx.layout)
    facts: list[Fact] = []
    ctl = _control_fact(rec, ctx)
    if rec.get("agent_in_control"):
        facts += _decision_facts(rec, row, ctx)
    if ctl:
        facts.append(ctl)
    m = _mode_fact(rec, row, ctx)
    if m:
        facts.append(m)
    sit = _situation_fact(row, ctx)
    if sit:
        facts.append(sit)
    ph = row["phase"]
    stage = STAGE_NAME.get(rec.get("stage"), rec.get("stage"))
    if not rec.get("agent_in_control"):
        who = "actuated fallback"
    elif row["override"]:
        who = f"agent asked {row['request']}, safety: {row['override_reason']}"
    elif rec.get("stage") != "green":
        who = "clearance"
    else:
        who = f"agent: {row['request']}" + (f" -> {row['applied_phase']}" if row["switch"] else "")
    head = f"{clock(rec['t'])} · {ph} {stage} · {who} · mode {rec['mode']}"
    return Explanation(rec["t"], head, facts, road_rows(rec, row, ctx))


def lanes_of(names: list[str], approach: str) -> list[str]:
    """Camera lanes of one road, from the logged state names."""
    return sorted({n.split(".")[0] for n in names if n.startswith("in_") and lane_approach(n.split(".")[0]) == approach})
