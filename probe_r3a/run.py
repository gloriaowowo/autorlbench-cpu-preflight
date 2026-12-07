"""CPU probe: RLlib TQC on Pendulum-v1 with the official example settings."""
import argparse, hashlib, json, math, os, shutil, sys, time

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["shipped", "control"], required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--timesteps", type=int, default=20000)
p.add_argument("--env", default="Pendulum-v1")
p.add_argument("--out", required=True)
args = p.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
import ray
target = os.path.join(os.path.dirname(ray.__file__), "rllib", "algorithms", "tqc", "torch",
                      "default_tqc_torch_rl_module.py")
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
installed = sha(target)
assert installed == sha(os.path.join(here, "module_shipped.py")), f"installed module differs: {installed}"
if args.arm == "control":
    shutil.copyfile(os.path.join(here, "module_control.py"), target)
print("ray", ray.__version__, "arm", args.arm, "module sha", sha(target), flush=True)

from torch import nn
from ray.rllib.algorithms.tqc.tqc import TQCConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig

config = (
    TQCConfig()
    .environment(args.env)
    .env_runners(num_env_runners=0, num_envs_per_env_runner=1)
    .learners(num_learners=0, num_gpus_per_learner=0)
    .training(
        initial_alpha=1.001,
        actor_lr=2e-4, critic_lr=8e-4, alpha_lr=9e-4, lr=None,
        target_entropy="auto",
        n_step=(2, 5),
        tau=0.005,
        train_batch_size_per_learner=256,
        target_network_update_freq=1,
        n_quantiles=25, n_critics=2, top_quantiles_to_drop_per_net=2,
        replay_buffer_config={"type": "PrioritizedEpisodeReplayBuffer", "capacity": 100000,
                              "alpha": 1.0, "beta": 0.0},
        num_steps_sampled_before_learning_starts=256,
    )
    .rl_module(model_config=DefaultModelConfig(
        fcnet_hiddens=[256, 256], fcnet_activation="relu",
        fcnet_kernel_initializer=nn.init.xavier_uniform_,
        head_fcnet_hiddens=[], head_fcnet_activation=None,
        head_fcnet_kernel_initializer="orthogonal_",
        head_fcnet_kernel_initializer_kwargs={"gain": 0.01},
        fusionnet_hiddens=[256, 256, 256], fusionnet_activation="relu",
    ))
    .reporting(metrics_num_episodes_for_smoothing=5, min_sample_timesteps_per_iteration=1000)
    .debugging(seed=args.seed)
)

def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "/"))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = v if math.isfinite(v) else str(v)
        else:
            try:
                f = float(v)
                out[key] = f if math.isfinite(f) else str(f)
            except Exception:
                pass
    return out

algo = config.build_algo()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
t0 = time.time()
with open(args.out, "w") as fh:
    it = 0
    while True:
        r = algo.train()
        it += 1
        row = flat(r)
        row = {k: v for k, v in row.items() if not k.startswith(("timers/", "perf/", "config/", "fault_tolerance/"))}
        row["_iter"], row["_wall_s"] = it, round(time.time() - t0, 1)
        fh.write(json.dumps(row) + "\n"); fh.flush()
        steps = r.get("num_env_steps_sampled_lifetime", 0)
        if it % 5 == 1:
            keys = [k for k in row if k.endswith(("episode_return_mean", "qf_mean", "qf_max", "qf_loss", "alpha_value", "critic_loss", "policy_loss", "actor_loss"))]
            print(it, steps, {k: row[k] for k in keys}, row["_wall_s"], flush=True)
        if steps >= args.timesteps or time.time() - t0 > 80 * 60:
            break
print("done", it, steps, round(time.time() - t0, 1))
algo.stop()
