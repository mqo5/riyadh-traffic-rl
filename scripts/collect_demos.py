"""Record SUMO actuated control as demonstrations for the behaviour-cloning warm start.

Usage:
  python scripts/collect_demos.py --config configs/phase4.yaml [--episodes N] [--workers N]
Episodes come from the training episode sampler (train days only) with agent.bc.demo_seed, so every
variant clones the same demonstrations (hard rule 5). Writes results/phase4/demos/actuated.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.agents.demonstrations import save_demos, superset_variant  # noqa: E402
from src.common.config import load_experiment  # noqa: E402


def _chunk(config: str, variant: str, eps: list[dict]) -> list[dict]:
    """Worker: libsumo errors cannot be pickled back to the parent, so they come back as RuntimeError."""
    try:
        return _chunk_inner(config, variant, eps)
    except Exception as e:
        raise RuntimeError(f"{type(e).__name__}: {e}") from None


def _chunk_inner(config: str, variant: str, eps: list[dict]) -> list[dict]:
    import src  # noqa: F401
    from src.agents.demonstrations import collect_episode
    cfg = load_experiment(config)
    return [collect_episode(cfg, variant, e) for e in eps]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase4.yaml")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    bc = cfg.rl.agent.bc
    n = args.episodes or bc.demo_episodes
    workers = args.workers or bc.demo_workers
    variant = superset_variant(cfg.rl.state.variants)

    from src.env.gym_env import TrafficSignalEnv
    sampler = TrafficSignalEnv(cfg, variant, seed=bc.demo_seed)
    episodes = [sampler.sample_episode() for _ in range(n)]
    chunks = [episodes[k::workers] for k in range(workers)]
    t0 = time.perf_counter()
    parts_by_chunk = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {k: ex.submit(_chunk, args.config, variant, c) for k, c in enumerate(chunks) if c}
        for k, f in futs.items():
            parts_by_chunk[k] = f.result()
            print(f"chunk {k}: {len(parts_by_chunk[k])} episodes ({time.perf_counter() - t0:.0f}s)", flush=True)
    # restore sampling order so the file does not depend on the worker count
    parts, eps = [None] * n, [None] * n
    for k, c in enumerate(chunks):
        for j, p in enumerate(parts_by_chunk.get(k, [])):
            parts[k + j * workers] = p
            eps[k + j * workers] = c[j]
    out = cfg.abs_path(cfg.paths.results_dir) / "demos"
    out.mkdir(parents=True, exist_ok=True)
    save_demos(out / "actuated.npz", parts, eps)
    y = np.concatenate([p["y"] for p in parts])
    ok = np.concatenate([p["ok"] for p in parts])
    r = np.concatenate([p["r"] for p in parts])
    info = {"episodes": n, "variant_recorded": variant, "decisions": int(len(y)),
            "cloneable": int(((y >= 0) & ok).sum()), "mean_reward": float(r.mean()),
            "mean_episode_return": float(np.mean([p["r"].sum() for p in parts])),
            "heavy_episodes": int(sum(e["heavy"] for e in eps)), "wall_s": round(time.perf_counter() - t0, 1)}
    (out / "actuated.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
