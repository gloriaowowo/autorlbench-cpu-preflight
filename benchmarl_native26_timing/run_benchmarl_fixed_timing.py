#!/usr/bin/env python3
"""Offline (--network=none) fixed-only native Torch 2.6 timing probe for BenchMARL Discrete MASAC on VMAS balance.

Measures 4 native iterations (24,000 frames: Iter 0 cold start + 10-episode deterministic eval + Iters 1..3
stationary post-warmup training iterations of 6,000 frames + 1,000 DiscreteSACLoss updates each; gracefully
stops after Iter 2 if Iter 1 > 45s so >=2 stationary iters finish cleanly inside 180s).

Pure compatibility + throughput + RSS measurement ONLY — zero effectiveness claim, zero buggy arm,
and full 3M healthy training is UNIMPLEMENTED and LOCKED until independent timing review.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any

_SCIENTIFIC_OR_HINT_RE = re.compile(
    r"(?:\bnan\b|\binf\b|\binfinity\b|\bnon[- ]?finite\b|\boverflow\b|\bunderflow\b"
    r"|\bdivid(?:e|ed|ing)\s+by\s+zero\b|\bdivision\s+by\s+zero\b|\bgradient(?:s)?\b"
    r"|\bshape\s+mismatch\b|\bcuda\b|\boom\b|\baction_value\b|\bshare_param_critic\b"
    r"|\bmasac\b|\bextension_warning\b|\bc\+\+\s+extension\b|\bbroadcast(?:ing|ed)?\b)",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_or_none(val: Any, ndigits: int | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return round(fv, ndigits) if ndigits is not None else fv


def _read_proc_mem_mib() -> dict[str, float | None]:
    rss_mib = hwm_mib = None
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                rss_mib = round(int(ln.split()[1]) / 1024.0, 2)
            elif ln.startswith("VmHWM:"):
                hwm_mib = round(int(ln.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return {"vm_rss_mib": rss_mib, "vm_hwm_mib": hwm_mib}


def classify_warning(phase: str, category: str, message: str, filename: str) -> str:
    """Prospective non-suppressing warning classifier (records verbatim; never censors).

    Separates known benign gym / VMAS / third-party deprecations from scientific/numerical
    or natural-hint warnings.
    """
    fn_low = str(filename).replace("\\", "/").lower()
    msg_low = str(message).lower()

    if _SCIENTIFIC_OR_HINT_RE.search(msg_low):
        return "scientific_or_hint_warning"
    if category == "RuntimeWarning":
        return "scientific_or_hint_warning"
    if "/benchmarl/algorithms/" in fn_low or "/torchrl/objectives/" in fn_low:
        return "scientific_or_hint_warning"

    is_benign_gym_notice = (
        ("gym has been unmaintained" in msg_low or "gym_notices" in fn_low or "/gym/" in fn_low)
        and category in ("DeprecationWarning", "PendingDeprecationWarning", "UserWarning")
    )
    is_benign_vmas_or_pyglet_import = (
        phase in ("import", "setup")
        and ("/vmas/" in fn_low or "/pyglet/" in fn_low)
        and category in ("DeprecationWarning", "PendingDeprecationWarning", "UserWarning")
    )
    is_benign_third_party_dep = (
        category in ("DeprecationWarning", "PendingDeprecationWarning", "FutureWarning")
        and ("/site-packages/" in fn_low or "/dist-packages/" in fn_low or "/pysite/" in fn_low)
    )
    if is_benign_gym_notice or is_benign_vmas_or_pyglet_import or is_benign_third_party_dep:
        return "benign_gym_vmas_or_third_party_deprecation"
    return "scientific_or_hint_warning"


def compute_horizon_projections(
    stationary_iter_times: list[float],
    eval_times: list[float],
    rss_iter1_mib: float | None,
    rss_last_mib: float | None,
    frames_iter1: int,
    frames_last: int,
) -> dict[str, Any]:
    """Compute grounded linear wall-clock projections (1.5M / 2.0M / 3.0M frames) and 1M-frame RSS estimate."""
    if not stationary_iter_times:
        raise RuntimeError("No stationary post-warmup iterations recorded for projection")
    t_iter_med = float(statistics.median(stationary_iter_times))
    t_eval_med = float(statistics.median(eval_times)) if eval_times else 0.0
    t_1_5m_min = round((250.0 * t_iter_med + 13.0 * t_eval_med) / 60.0, 2)
    t_2_0m_min = round((334.0 * t_iter_med + 17.0 * t_eval_med) / 60.0, 2)
    t_3_0m_min = round((500.0 * t_iter_med + 25.0 * t_eval_med) / 60.0, 2)

    rss_1m_proj_gib = None
    if rss_iter1_mib is not None and rss_last_mib is not None and frames_last > frames_iter1:
        slope_mib_per_frame = max(0.0, (rss_last_mib - rss_iter1_mib) / float(frames_last - frames_iter1))
        base_mib = max(0.0, rss_iter1_mib - slope_mib_per_frame * float(frames_iter1))
        rss_1m_proj_gib = round((base_mib + slope_mib_per_frame * 1_000_000.0) / 1024.0, 3)

    if t_iter_med > 60.0 or (rss_1m_proj_gib is not None and rss_1m_proj_gib > 11.0):
        recommendation = "AUTO_HOLD_OR_DROP_HORIZON_EXCEEDS_FREE_CPU_OR_RAM_LIMIT"
    elif t_3_0m_min <= 270.0 and (rss_1m_proj_gib is None or rss_1m_proj_gib <= 10.0):
        recommendation = "CANDIDATE_SINGLE_JOB_3_0M_HEALTHY_FIRST_PENDING_INDEPENDENT_REVIEW"
    elif t_3_0m_min <= 480.0:
        recommendation = "CANDIDATE_2_0M_SINGLE_JOB_OR_2STAGE_3_0M_CHECKPOINT_PENDING_INDEPENDENT_REVIEW"
    else:
        recommendation = "AUTO_HOLD_OR_DROP_HORIZON_EXCEEDS_FREE_CPU_OR_RAM_LIMIT"

    return {
        "stationary_iters_used": len(stationary_iter_times),
        "median_stationary_iter_s": round(t_iter_med, 4),
        "median_eval_s": round(t_eval_med, 4),
        "projected_T_1_5M_min": t_1_5m_min,
        "projected_T_2_0M_min": t_2_0m_min,
        "projected_T_3_0M_min": t_3_0m_min,
        "projected_1M_replay_buffer_rss_gib": rss_1m_proj_gib,
        "prospective_routing_recommendation": recommendation,
        "healthy_full_3m_unlocked_by_timing_run": False,
    }


def _module_param_hash_and_finite(module: Any) -> tuple[str, bool]:
    h = hashlib.sha256()
    all_fin = True
    n_hashed = 0
    for name, param in module.named_parameters():
        if getattr(param, "is_meta", False):
            continue
        arr = param.detach().cpu().contiguous().numpy()
        if not bool((arr == arr).all() and (abs(arr) < float("inf")).all()):
            all_fin = False
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
        n_hashed += 1
    if n_hashed == 0:
        all_fin = False
    return h.hexdigest(), all_fin


class _GracefulTimingStop(Exception):
    """Raised cleanly after Iter 3 (idx=2) if Iter 2 > 45s so >=2 stationary iters complete within 180s."""


class TimingTelemetryCallback:
    """Top-level pickleable BenchMARL Callback implementation for offline timing telemetry.

    Implements all 5 BenchMARL Callback hooks (`on_setup`, `on_batch_collected`, `on_train_step`,
    `on_train_end`, `on_evaluation_end`) and excludes the live `experiment` back-reference during
    `pickle.dump(self.callbacks, f)` in `Experiment._setup_name()` without altering live state.
    """

    def __init__(self, early_stop_iter2_sec: float = 45.0) -> None:
        self.experiment: Any = None
        self.early_stop_iter2_sec = float(early_stop_iter2_sec)
        self.iter_records: list[dict[str, Any]] = []
        self.eval_records: list[dict[str, Any]] = []
        self.setup_telemetry: dict[str, Any] = {}
        self.early_stopped_after_iter3 = False
        self._cur_iter_start = 0.0
        self._cur_collect_end = 0.0
        self._cur_rec: dict[str, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["experiment"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def on_setup(self) -> None:
        import torch

        exp = self.experiment
        assert exp.continuous_actions is False
        group = next(iter(exp.group_map.keys()))
        n_agents = len(exp.group_map[group])
        n_actions = int(exp.action_spec[group, "action"].space.n)
        loss_mod = exp.losses[group]
        init_loss_sha, init_loss_fin = _module_param_hash_and_finite(loss_mod)
        # Verify live critic output spec and final linear width match coupled (n_actions * n_agents,)
        q_mod = getattr(loss_mod, "qvalue_network", None)
        q_spec_shape: list[int] | None = None
        q_last_linear_out: int | None = None
        if q_mod is not None:
            try:
                sub0 = q_mod[0]
                leaf_spec = getattr(sub0, "output_leaf_spec", None)
                if leaf_spec is not None and hasattr(leaf_spec, "shape"):
                    q_spec_shape = [int(d) for d in leaf_spec.shape]
                else:
                    out_spec = getattr(sub0, "output_spec", None)
                    if out_spec is not None and "action_value" in out_spec.keys():
                        q_spec_shape = [int(d) for d in out_spec["action_value"].shape]
            except Exception:
                q_spec_shape = None
            try:
                linears = [m for m in q_mod.modules() if isinstance(m, torch.nn.Linear)]
                if linears:
                    q_last_linear_out = int(linears[-1].out_features)
            except Exception:
                q_last_linear_out = None
        expected_width = n_agents * n_actions
        coupled_width_verified = (
            (q_spec_shape == [expected_width] if q_spec_shape is not None else False)
            or (q_last_linear_out == expected_width if q_last_linear_out is not None else False)
        )
        if not coupled_width_verified:
            raise RuntimeError(
                f"Expected coupled critic width {expected_width}; got spec={q_spec_shape!r}, linear={q_last_linear_out!r}"
            )
        self.setup_telemetry.update({
            "group": group,
            "n_agents": n_agents,
            "n_actions": n_actions,
            "expected_coupled_critic_width": expected_width,
            "q_spec_shape_probe": q_spec_shape,
            "q_last_linear_out_features": q_last_linear_out,
            "coupled_critic_width_verified": coupled_width_verified,
            "off_policy_init_random_frames": int(exp.config.off_policy_init_random_frames),
            "off_policy_collected_frames_per_batch": int(exp.config.off_policy_collected_frames_per_batch),
            "off_policy_n_optimizer_steps": int(exp.config.off_policy_n_optimizer_steps),
            "off_policy_train_batch_size": int(exp.config.off_policy_train_batch_size),
            "off_policy_memory_size": int(exp.config.off_policy_memory_size),
            "evaluation_interval": int(exp.config.evaluation_interval),
            "evaluation_episodes": int(exp.config.evaluation_episodes),
            "init_loss_module_param_sha256": init_loss_sha,
            "init_loss_module_params_finite": init_loss_fin,
            "mem_after_setup": _read_proc_mem_mib(),
        })
        self._cur_iter_start = time.monotonic()

    def on_batch_collected(self, batch: Any) -> None:
        t_now = time.monotonic()
        exp = self.experiment
        self._cur_collect_end = t_now
        self._cur_rec = {
            "iter_index_0based": int(exp.n_iters_performed),
            "total_frames": int(exp.total_frames),
            "collected_frames": int(batch.numel()),
            "collection_s": round(t_now - self._cur_iter_start, 4),
            "mem_after_collect": _read_proc_mem_mib(),
        }

    def on_train_step(self, batch: Any, group: str) -> Any:
        return None

    def on_train_end(self, training_td: Any, group: str) -> None:
        import torch

        t_now = time.monotonic()
        exp = self.experiment
        train_s = round(t_now - self._cur_collect_end, 4)
        loss_stats: dict[str, Any] = {}
        all_losses_finite = True
        for key in training_td.keys(include_nested=True, leaves_only=True):
            kname = "/".join(key) if isinstance(key, tuple) else str(key)
            tens = training_td.get(key).detach().cpu().float().reshape(-1)
            fin = bool(torch.isfinite(tens).all().item()) and tens.numel() > 0
            if not fin:
                all_losses_finite = False
            loss_stats[kname] = {
                "mean": _finite_or_none(tens.mean().item(), 6) if fin else None,
                "min": _finite_or_none(tens.min().item(), 6) if fin else None,
                "max": _finite_or_none(tens.max().item(), 6) if fin else None,
                "count": int(tens.numel()),
                "all_finite": fin,
            }
        for req_k in ("loss_actor", "loss_qvalue", "loss_alpha"):
            if req_k not in loss_stats or not loss_stats[req_k]["all_finite"]:
                all_losses_finite = False
        loss_sha, loss_fin = _module_param_hash_and_finite(exp.losses[group])
        iter_s = round(t_now - self._cur_iter_start, 4)
        self._cur_rec.update({
            "group": group,
            "train_1000_updates_s": train_s,
            "iter_collect_plus_train_s": iter_s,
            "loss_stats": loss_stats,
            "all_losses_finite": all_losses_finite,
            "loss_module_params_finite": loss_fin,
            "loss_module_param_sha256": loss_sha,
            "mem_after_train": _read_proc_mem_mib(),
        })
        self.iter_records.append(self._cur_rec)
        self._cur_iter_start = time.monotonic()

        # Graceful early stop after Iter 3 (idx=2) if Iter 2 (idx=1) exceeded threshold (still yields >=2 stationary iters)
        if (
            int(exp.n_iters_performed) == 2
            and len(self.iter_records) >= 3
            and float(self.iter_records[1]["iter_collect_plus_train_s"]) > self.early_stop_iter2_sec
        ):
            self.early_stopped_after_iter3 = True
            raise _GracefulTimingStop("Iter 2 exceeded early-stop threshold; stopping cleanly after Iter 3")

    def on_evaluation_end(self, rollouts: list[Any]) -> None:
        t_now = time.monotonic()
        exp = self.experiment
        eval_s = round(t_now - self._cur_iter_start, 4)
        group = self.setup_telemetry["group"]
        ep_rets: list[float | None] = []
        ep_lens: list[int] = []
        all_fin = len(rollouts) > 0
        for r in rollouts:
            rew = r.get(("next", group, "reward"), None)
            if rew is None:
                rew = r.get(("next", "reward"), None)
            if rew is None:
                rew = r.get((group, "reward"), None)
            if rew is None:
                all_fin = False
                ep_rets.append(None)
                ep_lens.append(0)
                continue
            # Sum over episode time axis, mean over agents
            ep_r = float(rew.detach().cpu().float().sum(dim=0).mean().item())
            c_r = _finite_or_none(ep_r, 6)
            if c_r is None:
                all_fin = False
            ep_rets.append(c_r)
            ep_lens.append(int(rew.shape[0]))
        vals = [x for x in ep_rets if x is not None]
        self.eval_records.append({
            "iter_index_0based": int(exp.n_iters_performed),
            "total_frames": int(exp.total_frames),
            "n_eval_episodes": len(rollouts),
            "eval_elapsed_s": eval_s,
            "episode_returns": ep_rets,
            "episode_lengths": ep_lens,
            "mean_episode_return": _finite_or_none(sum(vals) / len(vals), 6) if all_fin and vals else None,
            "returns_all_finite": all_fin,
            "mem_after_eval": _read_proc_mem_mib(),
        })
        self._cur_iter_start = time.monotonic()


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline BenchMARL native Torch 2.6 fixed-only timing probe (4 iters / 24k frames)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-iters", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--early-stop-iter2-sec", type=float, default=45.0)
    ap.add_argument("--rss-cap-mib", type=float, default=4096.0)
    args = ap.parse_args()

    if int(args.max_iters) != 4:
        raise RuntimeError(f"Timing probe strictly fixes max_iters=4 (24,000 frames); got {args.max_iters}")

    t_wall0 = time.monotonic()
    deps = json.loads(args.manifest.read_text(encoding="utf-8"))
    img = deps["official_image"]
    bm = deps["upstream_benchmarl"]
    patch_spec = bm["minimal_coupled_2line_fix"]

    work_dir = args.work_dir.resolve()
    pysite_dir = work_dir / "pysite"
    bm_tree = work_dir / "benchmarl_fixed_src"
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    warn_jsonl = out_dir / "warnings_audit.jsonl"

    # Fail-closed check: masac.py MUST be exact minimal coupled 2-line fix (NO buggy arm, NO COMA)
    masac_p = bm_tree / patch_spec["target_relpath"]
    if not masac_p.is_file() or sha256_file(masac_p) != patch_spec["fixed_sha256"]:
        raise RuntimeError(f"Expected minimal coupled fixed masac.py sha256={patch_spec['fixed_sha256']}")

    # Non-suppressing verbatim warning audit hook
    phase_box = ["import"]
    captured_warnings: list[dict[str, Any]] = []
    orig_sw = warnings.showwarning

    def _observe_warning(message: Any, category: Any, filename: str, lineno: int, file: Any = None, line: Any = None) -> None:
        cat_name = getattr(category, "__name__", str(category))
        cls = classify_warning(phase_box[0], cat_name, str(message), str(filename))
        rec = {
            "phase": phase_box[0],
            "category": cat_name,
            "message": str(message),
            "filename": str(filename),
            "lineno": int(lineno),
            "classification": cls,
        }
        captured_warnings.append(rec)
        with warn_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")
        orig_sw(message, category, filename, lineno, file=file, line=line)

    warnings.showwarning = _observe_warning

    for p in (str(pysite_dir), str(bm_tree)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    t_imp0 = time.monotonic()
    import torch
    import tensordict
    import tensordict._C  # noqa: F401  # ABI check for CppExtension on baked torch 2.6.0
    import torchrl
    import torchrl._torchrl  # noqa: F401  # ABI check for CppExtension on baked torch 2.6.0
    import vmas
    import benchmarl
    from benchmarl.algorithms import MasacConfig
    from benchmarl.algorithms.masac import Masac
    from benchmarl.environments import VmasTask
    from benchmarl.experiment import Experiment, ExperimentConfig
    from benchmarl.models.mlp import MlpConfig

    import_elapsed_s = round(time.monotonic() - t_imp0, 4)
    phase_box[0] = "setup"

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    # Verify exact native Torch 2.6 + strict 0.7.2 pins + offline CPU + vendored BenchMARL origin
    assert str(torch.__version__).startswith(img["expected_torch_prefix"]), f"torch={torch.__version__}"
    assert not torch.cuda.is_available(), "Expected CPU-only container (cuda_available == False)"
    assert str(tensordict.__version__) == "0.7.2", f"tensordict={tensordict.__version__}"
    assert str(torchrl.__version__) == "0.7.2", f"torchrl={torchrl.__version__}"
    assert str(vmas.__version__) == "1.5.2", f"vmas={vmas.__version__}"
    masac_origin = Path(inspect.getsourcefile(Masac)).resolve()
    assert str(masac_origin).startswith(str(bm_tree) + os.sep), f"Masac imported outside {bm_tree}: {masac_origin}"
    assert sha256_file(masac_origin) == patch_spec["fixed_sha256"]

    # Native BenchMARL YAML config adapter (zero invented defaults; overrides ONLY discrete/headless/4-iter timing)
    exp_cfg = ExperimentConfig.get_from_yaml()
    exp_cfg.sampling_device = "cpu"
    exp_cfg.train_device = "cpu"
    exp_cfg.buffer_device = "cpu"
    exp_cfg.prefer_continuous_actions = False
    exp_cfg.render = False
    exp_cfg.loggers = ["csv"]
    exp_cfg.create_json = True
    exp_cfg.max_n_frames = None
    exp_cfg.max_n_iters = int(args.max_iters)
    native_log_dir = out_dir / "benchmarl_native_logs"
    native_log_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg.save_folder = str(native_log_dir)
    exp_cfg.checkpoint_at_end = False
    exp_cfg.checkpoint_interval = 0

    algo_cfg = MasacConfig.get_from_yaml()
    assert algo_cfg.share_param_critic is True
    task = VmasTask.BALANCE.get_from_yaml()
    model_cfg = MlpConfig.get_from_yaml()
    critic_model_cfg = MlpConfig.get_from_yaml()

    cb = TimingTelemetryCallback(early_stop_iter2_sec=float(args.early_stop_iter2_sec))
    exp = Experiment(
        task=task,
        algorithm_config=algo_cfg,
        model_config=model_cfg,
        critic_model_config=critic_model_cfg,
        seed=int(args.seed),
        config=exp_cfg,
        callbacks=[cb],
    )

    phase_box[0] = "train"
    t_run0 = time.monotonic()
    try:
        exp.run()
    except _GracefulTimingStop:
        pass  # Experiment.run() already invokes self.close() before re-raising
    run_elapsed_s = round(time.monotonic() - t_run0, 3)
    phase_box[0] = "postprocess"

    iter_records = cb.iter_records
    eval_records = cb.eval_records
    setup_telemetry = cb.setup_telemetry
    early_stopped_after_iter3 = cb.early_stopped_after_iter3
    native_config_pkl_exists = (Path(exp.folder_name) / "config.pkl").is_file()
    native_marl_eval_json_exists = (Path(exp.folder_name) / f"{exp.name}.json").is_file()

    stationary_records = iter_records[1:]  # Iters 2..4 (0-indexed 1..3) exclude Iter 0 cold start & eval
    stationary_times = [float(r["iter_collect_plus_train_s"]) for r in stationary_records]
    eval_times = [float(r["eval_elapsed_s"]) for r in eval_records]
    rss_iter1 = (iter_records[0].get("mem_after_train") or {}).get("vm_rss_mib") if iter_records else None
    rss_last = (iter_records[-1].get("mem_after_train") or {}).get("vm_rss_mib") if iter_records else None
    frames_iter1 = int(iter_records[0]["total_frames"]) if iter_records else 0
    frames_last = int(iter_records[-1]["total_frames"]) if iter_records else 0
    projections = compute_horizon_projections(stationary_times, eval_times, rss_iter1, rss_last, frames_iter1, frames_last)

    final_mem = _read_proc_mem_mib()
    peak_hwm = final_mem.get("vm_hwm_mib")
    benign_w = [w for w in captured_warnings if w["classification"] == "benign_gym_vmas_or_third_party_deprecation"]
    sci_w = [w for w in captured_warnings if w["classification"] == "scientific_or_hint_warning"]

    weights_changed = bool(
        iter_records
        and iter_records[-1].get("loss_module_param_sha256") != setup_telemetry.get("init_loss_module_param_sha256")
    )
    all_finite = bool(
        setup_telemetry.get("init_loss_module_params_finite") is True
        and len(iter_records) >= 3
        and all(r["all_losses_finite"] and r["loss_module_params_finite"] for r in iter_records)
        and len(eval_records) >= 1
        and all(r["returns_all_finite"] for r in eval_records)
    )
    rss_le_cap = peak_hwm is not None and peak_hwm <= float(args.rss_cap_mib)
    warnings_ok = len(sci_w) == 0

    passed = bool(
        all_finite
        and weights_changed
        and rss_le_cap
        and warnings_ok
        and len(stationary_times) >= 2
        and native_config_pkl_exists
        and native_marl_eval_json_exists
    )
    result = {
        "schema_version": "benchmarl_native26_timing_result_v1",
        "status": "PASS_TIMING_PROBE_ONLY" if passed else "FAIL_TIMING_PROBE",
        "passed": passed,
        "arm": "fixed_minimal_coupled_only",
        "healthy_full_3m_unlocked": False,
        "effectiveness_claimed": False,
        "seed": int(args.seed),
        "early_stopped_after_iter3": early_stopped_after_iter3,
        "runtime_versions": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_num_threads": int(torch.get_num_threads()),
            "tensordict": str(tensordict.__version__),
            "torchrl": str(torchrl.__version__),
            "vmas": str(vmas.__version__),
            "benchmarl": str(benchmarl.__version__),
            "masac_origin": str(masac_origin),
            "masac_sha256": sha256_file(masac_origin),
        },
        "setup_telemetry": setup_telemetry,
        "native_config_pkl_exists": native_config_pkl_exists,
        "native_marl_eval_json_exists": native_marl_eval_json_exists,
        "iterations_completed": len(iter_records),
        "iter_records": iter_records,
        "eval_records": eval_records,
        "weights_changed": weights_changed,
        "all_raw_metrics_finite": all_finite,
        "memory_final": final_mem,
        "rss_cap_mib": float(args.rss_cap_mib),
        "rss_le_cap": rss_le_cap,
        "horizon_projections": projections,
        "warnings_audit": {
            "total_warnings": len(captured_warnings),
            "benign_gym_vmas_or_third_party_deprecations": len(benign_w),
            "scientific_or_hint_warnings": len(sci_w),
            "warnings_policy_ok": warnings_ok,
            "benign_sample": benign_w[:10],
            "scientific_or_hint_sample": sci_w[:10],
        },
        "import_elapsed_s": import_elapsed_s,
        "run_elapsed_s": run_elapsed_s,
        "total_wall_s": round(time.monotonic() - t_wall0, 3),
    }
    res_p = out_dir / "timing_result.json"
    res_p.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
