"""Compare CV tracks with ground truth and estimate the Phase 2 camera-noise parameters.

Everything is restricted to the camera zones (UA-DETRAC leaves parked / far vehicles and two-wheelers
unannotated, so boxes outside the zones would count as false alarms unfairly).
  match_frames         per frame, Hungarian matching of predicted to true boxes (IoU >= iou_min)
  detection_table      every true in-zone box: distance, occluded-behind-large flag, detected?
  fit_detection        detection probability vs distance (linear, like the noise model)
  occlusion_hidden     extra miss probability behind vans / buses (the model's p_hidden_behind_large)
  false_positives      unmatched predicted boxes per lane per capture, and their halted share
  speed_errors         relative speed error of matched vehicles
  match_events         stop-line crossings / zone entries: recall and phantom events per lane-interval
  observation_errors   LaneObservation fields, CV vs truth (same observer on both)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.vision.geometry import covered_share, iou_matrix

BOX = ["x1", "y1", "x2", "y2"]


def match_frames(gt: pd.DataFrame, pred: pd.DataFrame, iou_min: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adds `match` (row index in the other table, -1 if none) and `iou` to copies of gt and pred."""
    gt, pred = gt.reset_index(drop=True).copy(), pred.reset_index(drop=True).copy()
    gm = np.full(len(gt), -1)
    pm = np.full(len(pred), -1)
    giou = np.zeros(len(gt))
    gi, pi = gt.groupby("frame").indices, pred.groupby("frame").indices
    for f, a in gi.items():
        b = pi.get(f)
        if b is None:
            continue
        iou = iou_matrix(gt.loc[a, BOX].to_numpy(), pred.loc[b, BOX].to_numpy())
        r, c = linear_sum_assignment(-iou)
        for i, j in zip(r, c):
            if iou[i, j] >= iou_min:
                gm[a[i]], pm[b[j]], giou[a[i]] = b[j], a[i], iou[i, j]
    gt["match"], gt["iou"], pred["match"] = gm, giou, pm
    return gt, pred


def behind_large(gt: pd.DataFrame, large: set[str], min_cover: float = 0.3) -> np.ndarray:
    """True boxes at least min_cover hidden by a large vehicle nearer the camera (lower in the image)."""
    out = np.zeros(len(gt), bool)
    for _, idx in gt.groupby("frame").indices.items():
        g = gt.iloc[idx]
        big = g[g.cls.isin(large)]
        if big.empty:
            continue
        cov = covered_share(g[BOX].to_numpy(), big[BOX].to_numpy())
        nearer = big.y2.to_numpy()[None, :] > g.y2.to_numpy()[:, None]
        same = g.index.to_numpy()[:, None] == big.index.to_numpy()[None, :]
        out[idx] = ((cov >= min_cover) & nearer & ~same).any(axis=1)
    return out


def detection_table(gt_m: pd.DataFrame, large: set[str], min_cover: float = 0.3) -> pd.DataFrame:
    """One row per true in-zone box: dist_m (to the stop line), behind_large, detected."""
    t = gt_m.copy()
    t["behind_large"] = behind_large(t, large, min_cover)
    t = t[t.in_zone]
    return pd.DataFrame({"dist_m": t.ry.to_numpy(), "behind_large": t.behind_large.to_numpy(),
                         "detected": (t.match >= 0).to_numpy(), "cls": t.cls.to_numpy()})


def fit_detection(det: pd.DataFrame, zone_length_m: float) -> dict:
    """Least-squares line p(d) = a + b d over unoccluded boxes -> p_near (d=0), p_far (d=zone length)."""
    d = det[~det.behind_large]
    if len(d) < 10:
        return {"p_near": np.nan, "p_far": np.nan, "n": len(d)}
    x, y = d.dist_m.to_numpy(), d.detected.to_numpy().astype(float)
    b, a = np.polyfit(x, y, 1)
    return {"p_near": float(np.clip(a, 0, 1)), "p_far": float(np.clip(a + b * zone_length_m, 0, 1)),
            "slope_per_m": float(b), "max_dist_m": float(x.max()), "rate": float(y.mean()), "n": len(d)}


def occlusion_hidden(det: pd.DataFrame, fit: dict, zone_length_m: float) -> dict:
    """p_hidden = 1 - P(detected | behind large) / P(detected expected at the same distances)."""
    occ = det[det.behind_large]
    if len(occ) < 10 or np.isnan(fit["p_near"]):
        return {"p_hidden": np.nan, "n": len(occ)}
    exp = fit["p_near"] + (fit["p_far"] - fit["p_near"]) * np.clip(occ.dist_m / zone_length_m, 0, 1)
    ratio = occ.detected.mean() / max(exp.mean(), 1e-9)
    return {"p_hidden": float(np.clip(1 - ratio, 0, 1)), "rate": float(occ.detected.mean()), "n": len(occ)}


def false_positives(pred_m: pd.DataFrame, n_frames: int, lanes: int, halt_speed: float) -> dict:
    """Unmatched in-zone predicted boxes per lane per capture (any frame is a possible capture)."""
    fp = pred_m[(pred_m.match < 0) & pred_m.in_zone]
    per = len(fp) / max(1, n_frames * lanes)
    halted = float((fp.speed < halt_speed).mean()) if len(fp) else np.nan
    return {"fp_per_lane_obs": per, "fp_halted_share": halted, "n_fp": len(fp)}


def speed_errors(gt_m: pd.DataFrame, pred_m: pd.DataFrame, min_speed: float = 2.0) -> pd.DataFrame:
    """Matched in-zone pairs with both speeds known and true speed >= min_speed: rel_err = pred/true - 1."""
    g = gt_m[(gt_m.match >= 0) & gt_m.in_zone & gt_m.speed.notna()]
    p = pred_m.loc[g.match.to_numpy()]
    out = pd.DataFrame({"true": g.speed.to_numpy(), "pred": p.speed.to_numpy(), "dist_m": g.ry.to_numpy()})
    out = out[out.pred.notna() & (out.true >= min_speed)]
    out["rel_err"] = out.pred / out.true - 1
    return out


def robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def match_events(true_ev: pd.DataFrame, pred_ev: pd.DataFrame, tol_frames: int) -> dict:
    """Greedy one-to-one matching of events (frame, lane) within tol_frames, same lane first, then any lane."""
    t = true_ev.sort_values("frame").reset_index(drop=True)
    p = pred_ev.sort_values("frame").reset_index(drop=True)
    used = np.zeros(len(p), bool)
    hit = same = 0
    for r in t.itertuples():
        cand = np.nonzero(~used & (np.abs(p.frame.to_numpy() - r.frame) <= tol_frames))[0] if len(p) else []
        if len(cand) == 0:
            continue
        lanes = p.lane.to_numpy()[cand]
        k = cand[lanes == r.lane][0] if (lanes == r.lane).any() else cand[0]
        used[k] = True
        hit += 1
        same += int(p.lane.to_numpy()[k] == r.lane)
    return {"n_true": len(t), "n_pred": len(p), "matched": hit, "same_lane": same,
            "recall": hit / len(t) if len(t) else np.nan, "phantom": int((~used).sum())}


def observation_errors(obs_true: pd.DataFrame, obs_pred: pd.DataFrame) -> pd.DataFrame:
    """Per (frame, lane): CV minus truth for count, queue, flows; speed error where both are known."""
    m = obs_true.merge(obs_pred, on=["frame", "lane"], suffixes=("_true", "_pred"))
    out = m[["frame", "lane"]].copy()
    for f in ["vehicle_count", "queue_length", "flow_in", "flow_out"]:
        out[f"{f}_true"] = m[f"{f}_true"]
        out[f"{f}_err"] = m[f"{f}_pred"] - m[f"{f}_true"]
    sp_t = pd.to_numeric(m.mean_speed_true, errors="coerce")
    sp_p = pd.to_numeric(m.mean_speed_pred, errors="coerce")
    out["mean_speed_true"] = sp_t
    out["mean_speed_err"] = sp_p - sp_t
    out["confidence"] = m.confidence_pred
    return out
