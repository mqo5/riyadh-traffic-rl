"""Fetch the Phase 6 UA-DETRAC sequences (frames + YOLO boxes) from the Zenodo archive.

  python scripts/fetch_detrac.py --config configs/phase6.yaml
Only the sequences listed in the config are downloaded, via HTTP range requests (resumable: finished
sequences are skipped). Output: <root>/<seq>/img/imgNNNNN.jpg and <root>/<seq>/labels/imgNNNNN.txt.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.vision.remote_zip import fetch_members, open_remote_zip  # noqa: E402

NAME = re.compile(r"UA-DETRAC/(images|labels)/(train|val)/(MVI_\d+)__(img\d+)\.(jpg|txt)$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase6.yaml")
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((repo / a.config).read_text(encoding="utf-8"))["data"]
    root = repo / cfg["root"]
    wanted = [s for part in cfg["sequences"].values() for s in part]
    z, url = open_remote_zip(cfg["zip_url"])
    infos = z.infolist()
    groups: dict[tuple[str, str], list] = defaultdict(list)
    split_of: dict[str, str] = {}
    for i in infos:
        m = NAME.match(i.filename)
        if m and m.group(3) in wanted:
            groups[(m.group(3), m.group(1))].append(i)
            split_of[m.group(3)] = m.group(2)
    for s in wanted:
        done = root / s / "done.json"
        if done.exists():
            print(f"{s}: done")
            continue
        n_bytes = 0
        for kind, sub in [("images", "img"), ("labels", "labels")]:
            mem = groups[(s, kind)]
            if not mem:
                raise SystemExit(f"{s}: no {kind} in the archive")
            out = {i.filename: root / s / sub / f"{NAME.match(i.filename).group(4)}.{NAME.match(i.filename).group(5)}"
                   for i in mem}
            n_bytes += fetch_members(url, mem, infos, out)
        n_img = len(groups[(s, "images")])
        done.write_text(json.dumps({"sequence": s, "split": split_of[s], "frames": n_img,
                                    "labels": len(groups[(s, "labels")]), "bytes": n_bytes}), encoding="utf-8")
        print(f"{s}: {n_img} frames, {n_bytes / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
