"""Build the SUMO network, signal programs and detectors from the experiment config.

Usage: python scripts/build_network.py --config configs/phase1.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_experiment  # noqa: E402
from src.env.network import build_network  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    net_dir = cfg.abs_path(cfg.paths.net_dir)
    info = build_network(cfg.intersection, net_dir)
    print(f"Built network in {net_dir}")
    print(f"  TLS links: {len(info.link_movements)}  movements: {info.link_movements}")
    for name, g in zip(info.phase_names, info.green_states):
        print(f"  {name:12s} {g}")


if __name__ == "__main__":
    main()
