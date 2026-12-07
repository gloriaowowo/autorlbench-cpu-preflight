#!/usr/bin/env python3
"""PPO on a Dict-observation goal environment through Tianshou's ShmemVectorEnv.

Follows examples/mujoco/mujoco_ppo.py (hyperparameters, initialisation) and the Dict
handling of examples/mujoco/fetch_her_ddpg.py (get_dict_state_decorator, ShmemVectorEnv).
Which Tianshou source tree is used is decided by PYTHONPATH; this script is identical
for both arms.

Evaluation runs in an in-process DummyVectorEnv with a deterministic policy, so the
evaluation path never touches the shared-memory worker.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import gymnasium_robotics  # noqa: F401  (import registers the robotics environments)
import numpy as np
import torch
from torch import nn
from torch.distributions import Distribution, Independent, Normal

import tianshou
from tianshou.algorithm import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.data import Collector, CollectStats, VectorReplayBuffer
from tianshou.env import DummyVectorEnv, ShmemVectorEnv
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils.net.common import ActorCritic, Net, get_dict_state_decorator
from tianshou.utils.net.continuous import ContinuousActorProbabilistic, ContinuousCritic

KEYS = ["observation", "achieved_goal", "desired_goal"]
EPISODES: list[dict[str, Any]] = []
MARKS: list[tuple[int, int, int]] = []


class EpisodeRecorder(gym.Wrapper):
    """Evaluation-only wrapper: records return, length and success of each finished episode."""

    def reset(self, **kwargs: Any) -> Any:
        self._ret, self._len, self._ever = 0.0, 0, 0.0
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> Any:
        obs, rew, terminated, truncated, info = self.env.step(action)
        self._ret += float(rew)
        self._len += 1
        success = float(info.get("is_success", info.get("success", 0.0)))
        self._ever = max(self._ever, success)
        if terminated or truncated:
            EPISODES.append(
                {"ret": self._ret, "len": self._len, "final_success": success, "ever_success": self._ever}
            )
        return obs, rew, terminated, truncated, info


def make_train_env(task: str) -> gym.Env:
    import gymnasium_robotics  # noqa: F401,F811  (needed inside spawned/forked workers)

    return gym.make(task)


def make_eval_env(task: str) -> gym.Env:
    return EpisodeRecorder(gym.make(task))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alias_probe(envs: ShmemVectorEnv) -> dict[str, Any]:
    """Does an observation returned earlier change after the next step? (no learning involved)"""
    obs, _ = envs.reset()
    first = obs[0]
    snapshot = copy.deepcopy({k: np.array(first[k]) for k in KEYS})
    acts = np.stack([envs.action_space[0].sample() for _ in range(len(envs))])
    for _ in range(3):
        envs.step(acts)
    changed = {k: bool(not np.array_equal(snapshot[k], first[k])) for k in KEYS}
    return {"retained_obs_changed_after_step": changed, "any_changed": any(changed.values())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="FetchReachDense-v4")
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epoch", type=int, default=25)
    p.add_argument("--epoch_num_steps", type=int, default=20000)
    p.add_argument("--collection_step_num_env_steps", type=int, default=2048)
    p.add_argument("--update_step_num_repetitions", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--buffer_size", type=int, default=4096)
    p.add_argument("--num_training_envs", type=int, default=8)
    p.add_argument("--num_test_envs", type=int, default=10)
    p.add_argument("--test_episodes", type=int, default=20)
    p.add_argument("--hidden_sizes", type=int, nargs="*", default=[64, 64])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--out", default="result.json")
    args = p.parse_args()

    torch.set_num_threads(2)
    t0 = time.time()
    env = gym.make(args.task)
    assert isinstance(env.observation_space, gym.spaces.Dict), "Dict observation space required"
    training_envs = ShmemVectorEnv([lambda: make_train_env(args.task) for _ in range(args.num_training_envs)])
    test_envs = DummyVectorEnv([lambda: make_eval_env(args.task) for _ in range(args.num_test_envs)])

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    training_envs.seed(args.seed)
    test_envs.seed(args.seed + 10000)

    probe = alias_probe(training_envs)
    print("alias_probe", json.dumps(probe), flush=True)

    state_shape = {k: env.observation_space[k].shape for k in KEYS}
    action_shape = env.action_space.shape
    dict_state_dec, flat_state_shape = get_dict_state_decorator(state_shape=state_shape, keys=KEYS)

    net_a = Net(state_shape=flat_state_shape, hidden_sizes=args.hidden_sizes, activation=nn.Tanh)
    actor = dict_state_dec(ContinuousActorProbabilistic)(
        preprocess_net=net_a, action_shape=action_shape, unbounded=True
    )
    net_c = Net(state_shape=flat_state_shape, hidden_sizes=args.hidden_sizes, activation=nn.Tanh)
    critic = dict_state_dec(ContinuousCritic)(preprocess_net=net_c)
    actor_critic = ActorCritic(actor, critic)

    torch.nn.init.constant_(actor.sigma_param, -0.5)
    for m in actor_critic.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            torch.nn.init.zeros_(m.bias)
    for m in actor.mu.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.zeros_(m.bias)
            m.weight.data.copy_(0.01 * m.weight.data)

    optim = AdamOptimizerFactory(lr=args.lr)
    optim.with_lr_scheduler_factory(
        LRSchedulerFactoryLinear(
            max_epochs=args.epoch,
            epoch_num_steps=args.epoch_num_steps,
            collection_step_num_env_steps=args.collection_step_num_env_steps,
        )
    )

    def dist(loc_scale: tuple[torch.Tensor, torch.Tensor]) -> Distribution:
        loc, scale = loc_scale
        return Independent(Normal(loc, scale), 1)

    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=dist,
        action_scaling=True,
        action_bound_method="clip",
        action_space=env.action_space,
        deterministic_eval=True,
    )
    algorithm: PPO = PPO(
        policy=policy,
        critic=critic,
        optim=optim,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        max_grad_norm=0.5,
        vf_coef=0.25,
        ent_coef=0.0,
        return_scaling=True,
        eps_clip=0.2,
        value_clip=True,
        dual_clip=None,
        advantage_normalization=False,
        recompute_advantage=True,
    )

    buffer = VectorReplayBuffer(args.buffer_size, len(training_envs))
    training_collector = Collector[CollectStats](algorithm, training_envs, buffer, exploration_noise=True)
    test_collector = Collector[CollectStats](algorithm, test_envs)

    def test_fn(epoch: int, env_step: int | None) -> None:
        MARKS.append((int(epoch), int(env_step or 0), len(EPISODES)))

    result = algorithm.run_training(
        OnPolicyTrainerParams(
            training_collector=training_collector,
            test_collector=test_collector,
            max_epochs=args.epoch,
            epoch_num_steps=args.epoch_num_steps,
            update_step_num_repetitions=args.update_step_num_repetitions,
            test_step_num_episodes=args.test_episodes,
            batch_size=args.batch_size,
            collection_step_num_env_steps=args.collection_step_num_env_steps,
            test_fn=test_fn,
            test_in_training=False,
            show_progress=False,
        )
    )
    print(result, flush=True)

    curve = []
    bounds = [m[2] for m in MARKS] + [len(EPISODES)]
    for (epoch, env_step, start), end in zip(MARKS, bounds[1:], strict=True):
        eps = EPISODES[start:end]
        if not eps:
            continue
        curve.append(
            {
                "epoch": epoch,
                "env_step": env_step,
                "n": len(eps),
                "mean_return": float(np.mean([e["ret"] for e in eps])),
                "final_success": float(np.mean([e["final_success"] for e in eps])),
                "ever_success": float(np.mean([e["ever_success"] for e in eps])),
                "mean_len": float(np.mean([e["len"] for e in eps])),
            }
        )
    for row in curve:
        print("eval", json.dumps(row), flush=True)

    subproc_path = Path(tianshou.__file__).parent / "env" / "worker" / "subproc.py"
    out = {
        "task": args.task,
        "arm": args.arm,
        "seed": args.seed,
        "config": vars(args),
        "alias_probe": probe,
        "curve": curve,
        "wall_sec": time.time() - t0,
        "tianshou_file": str(tianshou.__file__),
        "tianshou_version": tianshou.__version__,
        "subproc_sha256": sha256_file(subproc_path),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "gymnasium": gym.__version__,
            "gymnasium_robotics": gymnasium_robotics.__version__,
            "platform": platform.platform(),
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    training_envs.close()
    test_envs.close()


if __name__ == "__main__":
    main()
