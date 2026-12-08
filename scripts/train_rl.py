"""Train an RL signal controller (SB3 DQN) on 2-hour episodes of train days.

Usage:
  python scripts/train_rl.py --variant live --seed 1 --timesteps 150000
  python scripts/train_rl.py --variant hybrid --seed 2            # default: agent.pilot_timesteps
  python scripts/train_rl.py --variant live --seed 1 --init bc     # clone actuated, then PPO fine-tune
Writes results/phase4/models/<variant>_s<seed>/model.zip (+ meta.json), TensorBoard logs in runs/.
Every variant uses the same seeds, train days and timestep budget (hard rule 5).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import src  # noqa: E402,F401
from stable_baselines3 import DQN, PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from src.common.config import load_experiment  # noqa: E402


def make_env(config: str, variant: str, seed: int):
    def _init():
        import src  # noqa: F401  (SUMO path fix inside the worker process)
        from src.env.gym_env import TrafficSignalEnv
        return Monitor(TrafficSignalEnv(config, variant, seed=seed), info_keywords=())
    return _init


def _set_policy_trainable(model, on: bool) -> None:
    for m in (model.policy.mlp_extractor.policy_net, model.policy.action_net):
        for prm in m.parameters():
            prm.requires_grad_(on)


def warm_start(cfg, variant: str, seed: int, model, gamma: float, out: Path, name: str, n_envs: int) -> dict:
    """Clone the actuated demonstrations into the PPO policy; save the clone as its own model."""
    from src.agents.bc import pretrain
    from src.agents.demonstrations import load_demos
    from src.env.gym_env import state_names
    bc = cfg.rl.agent.bc
    approaches = list(cfg.intersection.approaches)        # = NetworkInfo.approaches
    demos_path = cfg.abs_path(cfg.paths.results_dir) / "demos" / "actuated.npz"
    demos = load_demos(demos_path, cfg, variant, approaches)
    lanes = list(np.load(demos_path)["lanes"])
    names = state_names(cfg, variant, lanes, approaches)
    phase_cols = [names.index(f"phase.{p}") for p in range(len(cfg.intersection.phases))]
    t0 = time.perf_counter()
    info = pretrain(model, demos, bc, gamma, seed, phase_cols, keep_next=cfg.intersection.fixed_order)
    info["wall_s"] = round(time.perf_counter() - t0, 1)
    f = info["final"]
    print(f"cloned actuated: val acc {f['val_acc']:.3f}, switch recall {f['val_switch_recall']:.3f}, "
          f"keep acc {f['val_keep_acc']:.3f}, value R2 {f.get('val_value_r2', float('nan')):.3f}", flush=True)
    (out / "bc_metrics.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    only = out.parent / f"{name}_bconly"
    only.mkdir(parents=True, exist_ok=True)
    model.save(only / "model.zip")
    (only / "meta.json").write_text(json.dumps({
        "variant": variant, "seed": seed, "timesteps": 0, "n_envs": n_envs, "algo": "ppo", "init": "bc",
        "bc": info["final"], "state_blocks": cfg.rl.state.variants[variant]}, indent=2), encoding="utf-8")
    return info["final"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase4.yaml")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--algo", default=None, choices=["dqn", "ppo"])
    ap.add_argument("--gamma", type=float, default=None, help="override the configured discount")
    ap.add_argument("--init", default="scratch", choices=["scratch", "bc"],
                    help="bc: clone SUMO actuated (results/phase4/demos) before PPO fine-tuning")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    ag = cfg.rl.agent
    default_steps = ag.bc.timesteps if args.init == "bc" else ag.pilot_timesteps
    steps = default_steps if args.timesteps is None else args.timesteps
    n_envs = args.n_envs or ag.n_envs
    name = f"{args.variant}_s{args.seed}{('_' + args.tag) if args.tag else ''}"
    out = cfg.abs_path(cfg.paths.results_dir) / "models" / name
    out.mkdir(parents=True, exist_ok=True)

    venv = SubprocVecEnv([make_env(args.config, args.variant, args.seed * 1000 + k) for k in range(n_envs)],
                         start_method="spawn")
    algo = "ppo" if args.init == "bc" else (args.algo or ag.algo)
    tb = str(cfg.abs_path(Path("runs")))
    bc_info = None
    if args.init == "bc":
        d = ag.bc.finetune if args.gamma is None else ag.bc.finetune.model_copy(update={"gamma": args.gamma})
        model = PPO("MlpPolicy", venv, learning_rate=d.learning_rate, n_steps=d.n_steps, batch_size=d.batch_size,
                    n_epochs=d.n_epochs, gamma=d.gamma, gae_lambda=d.gae_lambda, clip_range=d.clip_range,
                    ent_coef=d.ent_coef, policy_kwargs={"net_arch": d.net_arch}, seed=args.seed, verbose=0,
                    tensorboard_log=tb, device="cpu")
        bc_info = warm_start(cfg, args.variant, args.seed, model, d.gamma, out, name, n_envs)
    elif algo == "dqn":
        d = ag.dqn if args.gamma is None else ag.dqn.model_copy(update={"gamma": args.gamma})
        model = DQN("MlpPolicy", venv, learning_rate=d.learning_rate, buffer_size=d.buffer_size,
                    learning_starts=d.learning_starts, batch_size=d.batch_size, gamma=d.gamma,
                    train_freq=d.train_freq, gradient_steps=d.gradient_steps,
                    target_update_interval=d.target_update_interval, exploration_fraction=d.exploration_fraction,
                    exploration_final_eps=d.exploration_final_eps, policy_kwargs={"net_arch": d.net_arch},
                    seed=args.seed, verbose=0, tensorboard_log=tb, device="cpu")
    else:
        d = ag.ppo if args.gamma is None else ag.ppo.model_copy(update={"gamma": args.gamma})
        model = PPO("MlpPolicy", venv, learning_rate=d.learning_rate, n_steps=d.n_steps, batch_size=d.batch_size,
                    n_epochs=d.n_epochs, gamma=d.gamma, gae_lambda=d.gae_lambda, clip_range=d.clip_range,
                    ent_coef=d.ent_coef, policy_kwargs={"net_arch": d.net_arch}, seed=args.seed, verbose=0,
                    tensorboard_log=tb, device="cpu")
    t0 = time.perf_counter()
    ckpt = CheckpointCallback(save_freq=max(1, ag.checkpoint_every // n_envs), save_path=str(out / "checkpoints"),
                              name_prefix="model")
    warm = min(ag.bc.critic_warmup_steps, steps) if args.init == "bc" else 0
    if warm:                                    # value head only: the cloned policy stays as it is
        _set_policy_trainable(model, False)
        model.learn(total_timesteps=warm, tb_log_name=name, progress_bar=False, callback=ckpt)
        _set_policy_trainable(model, True)
    if steps - warm > 0:
        model.learn(total_timesteps=steps - warm, tb_log_name=name, progress_bar=False, callback=ckpt,
                    reset_num_timesteps=not warm)
    wall = time.perf_counter() - t0
    model.save(out / "model.zip")
    venv.close()
    (out / "meta.json").write_text(json.dumps({
        "variant": args.variant, "seed": args.seed, "timesteps": steps, "n_envs": n_envs, "algo": algo,
        "init": args.init, "bc": bc_info,
        "wall_s": round(wall, 1), "hyperparameters": d.model_dump(), "env": cfg.rl.env.model_dump(mode="json"),
        "reward": cfg.rl.reward.model_dump(), "state_blocks": cfg.rl.state.variants[args.variant],
    }, indent=2), encoding="utf-8")
    print(f"trained {name}: {steps} steps in {wall / 60:.1f} min -> {out / 'model.zip'}")


if __name__ == "__main__":
    main()
