"""Run YOLO + ByteTrack on the Phase 6 UA-DETRAC sequences (use the vision venv: .venv-cv).

  .venv-cv\\Scripts\\python scripts/run_cv.py --config configs/phase6.yaml --split dev [--models yolo11n ...]
Output: <results>/tracks/<model>/<seq>.parquet and <results>/tracks/<model>/timing.csv (resumable).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.vision.detect import run_sequence  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase6.yaml")
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / a.config).read_text(encoding="utf-8"))
    det = cfg["detector"]
    root = REPO / cfg["data"]["root"]
    out_root = REPO / cfg["results_dir"] / "tracks"
    wdir = REPO / det["weights_dir"]
    wdir.mkdir(parents=True, exist_ok=True)
    for m in a.models or det["candidates"]:
        out = out_root / m
        out.mkdir(parents=True, exist_ok=True)
        tfile = out / "timing.csv"
        timing = pd.read_csv(tfile) if tfile.exists() else pd.DataFrame(columns=["sequence", "frames", "seconds", "fps"])
        for s in cfg["data"]["sequences"][a.split]:
            if (out / f"{s}.parquet").exists():
                continue
            if not (root / s / "done.json").exists():
                print(f"{s}: not downloaded yet, skipped")
                continue
            tracks, t = run_sequence(wdir / f"{m}.pt", root / s / "img", REPO / det["tracker"], det["imgsz"], det["conf"])
            tracks.to_parquet(out / f"{s}.parquet", index=False)
            timing = pd.concat([timing[timing.sequence != s], pd.DataFrame([{"sequence": s, **t}])], ignore_index=True)
            timing.to_csv(tfile, index=False)
            print(f"{m} {s}: {len(tracks)} boxes, {tracks.track_id.nunique()} tracks, {t['fps']:.0f} fps", flush=True)


if __name__ == "__main__":
    main()
