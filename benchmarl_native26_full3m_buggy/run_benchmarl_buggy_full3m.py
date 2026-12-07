#!/usr/bin/env python3
"""Offline matched buggy native Torch 2.6 full 3.0M runner for Discrete MASAC / VMAS balance.

Executes the exact frozen native BenchMARL 3.0M recipe on a single locked seed (seed=1):
- max_n_frames=3_000_000 (500 iters x 6,000 frames = 500,000 DiscreteSACLoss updates)
- off_policy_memory_size=1_000_000, evaluation_interval=120_000, evaluation_episodes=10
- evaluation_deterministic_actions=True -> exact 26 native deterministic eval checkpoints (6k, 120k..3.00M)
- Exact unmodified upstream masac.py, critic width 9 shared across four agents.

Enforces:
- Fixed-arm health gates remain descriptive data; strict completion/finiteness/RSS caps remain execution gates.
- Pre-frozen large-gap PILOT: fixed final-five 65.2859828 minus buggy final-five >=15 AND buggy <55.
- One seed is not qualification or paired randomness; the changed head width changes initialization draws.
- Live held-out evaluation isolation audit & guard: validates empirically whether native _evaluation_loop
  perturbs Python/NumPy/Torch RNG or module states, and guards Python/NumPy/Torch RNG, module .training
  modes, parameter SHA-256 invariance, and separate eval/train env state without altering native training.
- Bounded deterministic raw artifact bundle (native CSV logs, marl-eval JSON, config.pkl, verbatim
  warnings_audit.jsonl; weights excluded) capped at <=10 MiB compressed for chunked base64 log recovery.
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import statistics
import sys
import tarfile
import time
import warnings
from pathlib import Path, PurePosixPath
from decimal import Decimal
from typing import Any, Callable

LOCKED_SEED = 1
LOCKED_MAX_FRAMES = 3_000_000
EXPECTED_ITERS = 500
EXPECTED_FRAMES_PER_ITER = 6_000
EXPECTED_UPDATES_PER_ITER = 1_000
EXPECTED_TOTAL_UPDATES = 500_000
EXPECTED_EVAL_INTERVAL = 120_000
EXPECTED_EVAL_EPISODES = 10
EXPECTED_EVAL_FRAMES = [6_000] + [120_000 * k for k in range(1, 26)]
EXPECTED_N_AGENTS = 4
EXPECTED_N_ACTIONS = 9
EXPECTED_COUPLED_CRITIC_WIDTH = 9
FIXED_FINAL_FIVE = Decimal("65.2859828")
PILOT_GAP_MIN = Decimal("15")
BUGGY_FINAL_FIVE_MAX_EXCLUSIVE = Decimal("55")

MAX_RSS_CAP_MIB = 6144.0
MAX_RAW_BUNDLE_COMPRESSED_BYTES = 10 * 1024 * 1024  # 10 MiB
DEFAULT_RAW_BUNDLE_CHUNK_CHARS = 3072  # ~3 KiB per line (multiple of 4)

GATE_FINAL_5_MEAN_MIN = 55.0
GATE_FINAL_MEAN_MIN = 52.0
GATE_NET_GAIN_MIN = 50.0
GATE_LATE_STABILITY_DROP_MAX = 12.0

RAW_BUNDLE_BEGIN_MARKER = "=== BENCHMARL_NATIVE26_FULL3M_RAW_BUNDLE_BEGIN ==="
RAW_BUNDLE_DATA_BEGIN_MARKER = "=== BENCHMARL_NATIVE26_FULL3M_RAW_BUNDLE_DATA_BEGIN ==="
RAW_BUNDLE_DATA_END_MARKER = "=== BENCHMARL_NATIVE26_FULL3M_RAW_BUNDLE_DATA_END ==="
RAW_BUNDLE_END_MARKER = "=== BENCHMARL_NATIVE26_FULL3M_RAW_BUNDLE_END ==="

_EXCLUDED_WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors")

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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    """Prospective non-suppressing warning classifier (records verbatim; never censors)."""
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


def should_record_periodic_iter(iter_idx_0based: int, total_expected_iters: int = EXPECTED_ITERS, stride: int = 20) -> bool:
    """Select compact periodic telemetry checkpoints (first 5, last 5, and every stride-th 1-based iter)."""
    if iter_idx_0based < 5 or iter_idx_0based >= (total_expected_iters - 5):
        return True
    return ((iter_idx_0based + 1) % stride) == 0


def evaluate_full3m_health_gates(eval_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate frozen prospective 3.0M fixed-only health gates on raw native eval checkpoints."""
    frames = [int(r.get("total_frames", -1)) for r in eval_records]
    exact_frames_match = (len(eval_records) == len(EXPECTED_EVAL_FRAMES)) and (frames == EXPECTED_EVAL_FRAMES)
    all_finite = bool(eval_records) and all(
        bool(r.get("returns_all_finite")) and _finite_or_none(r.get("mean_episode_return")) is not None
        for r in eval_records
    )
    all_ep_counts_ok = bool(eval_records) and all(
        int(r.get("n_eval_episodes", -1)) == EXPECTED_EVAL_EPISODES for r in eval_records
    )

    means: list[float] = []
    if all_finite:
        means = [float(r["mean_episode_return"]) for r in eval_records]

    init_eval_mean = round(means[0], 6) if means else None
    final_eval_mean = round(means[-1], 6) if means else None
    final_3_eval_mean = round(sum(means[-3:]) / 3.0, 6) if len(means) >= 3 else None
    final_5_eval_mean = round(sum(means[-5:]) / 5.0, 6) if len(means) >= 5 else None
    diagnostic_second_half_13_eval_mean = round(sum(means[-13:]) / 13.0, 6) if len(means) >= 13 else None

    peak_eval_mean = None
    peak_eval_frames = None
    if means:
        peak_idx = max(range(len(means)), key=lambda i: means[i])
        peak_eval_mean = round(means[peak_idx], 6)
        peak_eval_frames = int(eval_records[peak_idx].get("total_frames", -1))

    net_gain_vs_init = (
        round(final_5_eval_mean - init_eval_mean, 6)
        if final_5_eval_mean is not None and init_eval_mean is not None
        else None
    )

    gate_final_5 = final_5_eval_mean is not None and final_5_eval_mean >= GATE_FINAL_5_MEAN_MIN
    gate_final = final_eval_mean is not None and final_eval_mean >= GATE_FINAL_MEAN_MIN
    gate_net_gain = net_gain_vs_init is not None and net_gain_vs_init >= GATE_NET_GAIN_MIN
    gate_stability = (
        final_3_eval_mean is not None
        and peak_eval_mean is not None
        and final_3_eval_mean >= (peak_eval_mean - GATE_LATE_STABILITY_DROP_MAX)
    )

    health_gates_passed = bool(
        exact_frames_match
        and all_finite
        and all_ep_counts_ok
        and gate_final_5
        and gate_final
        and gate_net_gain
        and gate_stability
    )
    return {
        "primary_metric": "eval/agents/reward/episode_reward_mean",
        "checkpoint_count": len(eval_records),
        "expected_checkpoint_count": len(EXPECTED_EVAL_FRAMES),
        "exact_eval_frames_match": exact_frames_match,
        "all_eval_returns_finite": all_finite,
        "all_eval_episode_counts_eq_10": all_ep_counts_ok,
        "init_eval_mean": init_eval_mean,
        "final_eval_mean": final_eval_mean,
        "final_3_eval_mean": final_3_eval_mean,
        "final_5_eval_mean": final_5_eval_mean,
        "peak_eval_mean": peak_eval_mean,
        "peak_eval_frames": peak_eval_frames,
        "net_gain_vs_init": net_gain_vs_init,
        "diagnostic_second_half_13_eval_mean": diagnostic_second_half_13_eval_mean,
        "thresholds": {
            "final_5_eval_mean_min": GATE_FINAL_5_MEAN_MIN,
            "final_eval_mean_min": GATE_FINAL_MEAN_MIN,
            "net_gain_vs_init_min": GATE_NET_GAIN_MIN,
            "late_stability_max_drop_from_peak": GATE_LATE_STABILITY_DROP_MAX,
        },
        "gate_final_5_eval_mean_ge_55": gate_final_5,
        "gate_final_eval_mean_ge_52": gate_final,
        "gate_net_gain_vs_init_ge_50": gate_net_gain,
        "gate_late_stability_final3_ge_peak_minus_12": gate_stability,
        "health_gates_passed": health_gates_passed,
    }


def verify_marl_eval_json(
    json_path: Path,
    eval_records: list[dict[str, Any]],
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Cross-verify native BenchMARL marl-eval JSON checkpoints against callback eval records."""
    if not json_path.is_file():
        return {
            "exists": False,
            "valid_json": False,
            "checkpoint_count": 0,
            "frames_exact_match": False,
            "means_match": False,
            "max_abs_mean_diff": None,
            "error": f"marl-eval JSON missing: {json_path.name}",
        }
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "exists": True,
            "valid_json": False,
            "checkpoint_count": 0,
            "frames_exact_match": False,
            "means_match": False,
            "max_abs_mean_diff": None,
            "error": f"Invalid JSON: {exc}",
        }

    def _extract_reward_list(step_node: dict[str, Any]) -> list[float] | None:
        candidates: list[tuple[int, list[float]]] = []

        def _collect(obj: Any, prefix: str = "") -> None:
            if not isinstance(obj, dict):
                return
            for k, v in obj.items():
                if k == "step_count":
                    continue
                full_k = f"{prefix}/{k}" if prefix else str(k)
                low_k = full_k.lower()
                if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                    if "len" in low_k or "time" in low_k or "duration" in low_k:
                        continue
                    if low_k in ("return", "agents/return", "episode_reward_mean", "agents/episode_reward_mean"):
                        prio = 0
                    elif "return" in low_k or "episode_reward" in low_k:
                        prio = 1
                    elif "reward" in low_k:
                        prio = 2
                    else:
                        prio = 3
                    candidates.append((prio, [float(x) for x in v]))
                elif isinstance(v, dict):
                    _collect(v, full_k)

        _collect(step_node)
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    found_steps: list[tuple[int, float | None]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if "step_count" in node and isinstance(node["step_count"], (int, float)) and not isinstance(node["step_count"], bool):
                sc = int(node["step_count"])
                ret_vals = _extract_reward_list(node)
                mean_val = (sum(ret_vals) / len(ret_vals)) if ret_vals else None
                found_steps.append((sc, _finite_or_none(mean_val, 6)))
            else:
                for k, v in node.items():
                    if k == "absolute_metrics":
                        continue
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)
    # Fallback: direct frame-keyed dicts (e.g., {"6000": {"return": [...]}}) if step_count field absent
    if not found_steps:
        def _walk_frame_keys(node: Any) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    if k == "absolute_metrics":
                        continue
                    if isinstance(k, str) and k.isdigit() and isinstance(v, dict):
                        ret_vals = _extract_reward_list(v)
                        if ret_vals is not None:
                            found_steps.append((int(k), _finite_or_none(sum(ret_vals) / len(ret_vals), 6)))
                            continue
                    _walk_frame_keys(v)
            elif isinstance(node, list):
                for item in node:
                    _walk_frame_keys(item)
        _walk_frame_keys(payload)
    found_steps.sort(key=lambda pair: pair[0])

    exp_frames = [int(r["total_frames"]) for r in eval_records]
    got_frames = [sc for sc, _ in found_steps]
    frames_exact_match = (len(found_steps) == len(eval_records)) and (got_frames == exp_frames)

    max_diff: float | None = None
    means_match = False
    if frames_exact_match and eval_records:
        diffs: list[float] = []
        ok = True
        for (_, m_json), rec in zip(found_steps, eval_records):
            m_cb = _finite_or_none(rec.get("mean_episode_return"))
            if m_json is None or m_cb is None:
                ok = False
                break
            diffs.append(abs(m_json - m_cb))
        if ok and diffs:
            max_diff = round(max(diffs), 6)
            means_match = max_diff <= tol

    return {
        "exists": True,
        "valid_json": True,
        "checkpoint_count": len(found_steps),
        "frames_exact_match": frames_exact_match,
        "means_match": means_match,
        "max_abs_mean_diff": max_diff,
        "error": None if (frames_exact_match and means_match) else "marl-eval step_count or mean mismatch",
    }


def _digest_py_rng_state(state: Any) -> str:
    return sha256_bytes(repr(state).encode("utf-8"))


def _digest_np_rng_state(state: tuple[Any, ...]) -> str:
    h = hashlib.sha256()
    h.update(str(state[0]).encode("utf-8"))
    h.update(b"|")
    keys = state[1]
    h.update(keys.tobytes() if hasattr(keys, "tobytes") else repr(keys).encode("utf-8"))
    h.update(f"|{int(state[2])}|{int(state[3])}|{repr(float(state[4]))}".encode("utf-8"))
    return h.hexdigest()


def _digest_torch_rng_state(state: Any) -> str:
    if hasattr(state, "detach"):
        raw = state.detach().cpu().contiguous().numpy().tobytes()
    elif isinstance(state, (bytes, bytearray)):
        raw = bytes(state)
    else:
        raw = repr(state).encode("utf-8")
    return sha256_bytes(raw)


def _default_rng_backend() -> dict[str, Callable[..., Any]]:
    import numpy as np
    import torch

    def _get_np() -> tuple[Any, ...]:
        s = np.random.get_state()
        return (s[0], s[1].copy(), int(s[2]), int(s[3]), float(s[4]))

    return {
        "get_py": random.getstate,
        "set_py": random.setstate,
        "hash_py": _digest_py_rng_state,
        "get_np": _get_np,
        "set_np": np.random.set_state,
        "hash_np": _digest_np_rng_state,
        "get_torch": lambda: torch.get_rng_state().clone(),
        "set_torch": torch.set_rng_state,
        "hash_torch": _digest_torch_rng_state,
    }


def _unwrap_env_object_ids(env: Any) -> set[int]:
    ids: set[int] = set()
    cur = env
    for _ in range(16):
        if cur is None or id(cur) in ids:
            break
        ids.add(id(cur))
        nxt = getattr(cur, "base_env", None)
        if nxt is None:
            nxt = getattr(cur, "_env", None)
        if nxt is None:
            nxt = getattr(cur, "env", None)
        cur = nxt
    return ids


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


def _snapshot_training_modes(module: Any) -> dict[str, bool]:
    return {name: bool(mod.training) for name, mod in module.named_modules()}


def _restore_training_modes(module: Any, modes: dict[str, bool]) -> None:
    for name, mod in module.named_modules():
        if name in modes:
            mod.train(bool(modes[name]))


def create_guarded_eval_wrapper(
    orig_eval_fn: Callable[[], Any],
    *,
    policy: Any,
    loss_module: Any,
    collector: Any,
    test_env: Any,
    on_audit_record: Callable[[dict[str, Any]], None],
    param_hasher: Callable[[Any], tuple[str, bool]] = _module_param_hash_and_finite,
    rng_backend: dict[str, Callable[..., Any]] | None = None,
) -> Callable[[], Any]:
    """Wrap native _evaluation_loop to empirically detect RNG perturbation and guard training state."""
    rb = rng_backend or _default_rng_backend()
    test_ids = _unwrap_env_object_ids(test_env)
    train_env_init = getattr(collector, "env", None) if collector is not None else None
    train_ids = _unwrap_env_object_ids(train_env_init)
    separate_env_ok = bool(test_ids) and bool(train_ids) and test_ids.isdisjoint(train_ids)

    def _guarded_eval() -> Any:
        py_before = rb["get_py"]()
        np_before = rb["get_np"]()
        torch_before = rb["get_torch"]()
        py_before_sha = rb["hash_py"](py_before)
        np_before_sha = rb["hash_np"](np_before)
        torch_before_sha = rb["hash_torch"](torch_before)

        policy_sha_before, policy_fin_before = param_hasher(policy)
        loss_sha_before, loss_fin_before = param_hasher(loss_module)
        policy_modes_before = _snapshot_training_modes(policy)
        loss_modes_before = _snapshot_training_modes(loss_module)

        collector_frames_before = getattr(collector, "_frames", None) if collector is not None else None
        train_env_before = getattr(collector, "env", None) if collector is not None else None
        train_env_id_before = id(train_env_before) if train_env_before is not None else None

        py_perturbed = np_perturbed = torch_perturbed = False
        policy_sha_after = ""
        loss_sha_after = ""
        policy_fin_after = loss_fin_after = False
        eval_exc: BaseException | None = None

        try:
            policy.eval()
            res = orig_eval_fn()
            py_perturbed = rb["hash_py"](rb["get_py"]()) != py_before_sha
            np_perturbed = rb["hash_np"](rb["get_np"]()) != np_before_sha
            torch_perturbed = rb["hash_torch"](rb["get_torch"]()) != torch_before_sha
            policy_sha_after, policy_fin_after = param_hasher(policy)
            loss_sha_after, loss_fin_after = param_hasher(loss_module)
            return res
        except BaseException as exc:
            eval_exc = exc
            raise
        finally:
            rb["set_py"](py_before)
            rb["set_np"](np_before)
            rb["set_torch"](torch_before)
            _restore_training_modes(policy, policy_modes_before)
            _restore_training_modes(loss_module, loss_modes_before)

            if eval_exc is None:
                post_py_ok = rb["hash_py"](rb["get_py"]()) == py_before_sha
                post_np_ok = rb["hash_np"](rb["get_np"]()) == np_before_sha
                post_torch_ok = rb["hash_torch"](rb["get_torch"]()) == torch_before_sha
                policy_modes_ok = _snapshot_training_modes(policy) == policy_modes_before
                loss_modes_ok = _snapshot_training_modes(loss_module) == loss_modes_before
                policy_sha_ok = policy_fin_before and policy_fin_after and (policy_sha_after == policy_sha_before)
                loss_sha_ok = loss_fin_before and loss_fin_after and (loss_sha_after == loss_sha_before)
                collector_frames_ok = (
                    getattr(collector, "_frames", None) == collector_frames_before
                    if collector is not None
                    else True
                )
                train_env_after = getattr(collector, "env", None) if collector is not None else None
                train_env_id_ok = (id(train_env_after) if train_env_after is not None else None) == train_env_id_before

                audit = {
                    "separate_test_env_verified": separate_env_ok,
                    "native_eval_perturbed_py_rng": bool(py_perturbed),
                    "native_eval_perturbed_np_rng": bool(np_perturbed),
                    "native_eval_perturbed_torch_rng": bool(torch_perturbed),
                    "post_guard_py_rng_preserved": bool(post_py_ok),
                    "post_guard_np_rng_preserved": bool(post_np_ok),
                    "post_guard_torch_rng_preserved": bool(post_torch_ok),
                    "policy_param_sha_invariant": bool(policy_sha_ok),
                    "loss_param_sha_invariant": bool(loss_sha_ok),
                    "policy_training_modes_restored": bool(policy_modes_ok),
                    "loss_training_modes_restored": bool(loss_modes_ok),
                    "collector_frames_unchanged": bool(collector_frames_ok),
                    "train_env_identity_unchanged": bool(train_env_id_ok),
                    "eval_isolation_ok": bool(
                        separate_env_ok
                        and post_py_ok
                        and post_np_ok
                        and post_torch_ok
                        and policy_sha_ok
                        and loss_sha_ok
                        and policy_modes_ok
                        and loss_modes_ok
                        and collector_frames_ok
                        and train_env_id_ok
                    ),
                }
                on_audit_record(audit)
                if not audit["eval_isolation_ok"]:
                    raise RuntimeError(f"Held-out evaluation isolation guard failed: {json.dumps(audit, sort_keys=True)}")

    return _guarded_eval


def _inspect_native_eval_source(exp: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "eval_loop_source_available": False,
        "eval_loop_has_local_seed_decorator": None,
        "eval_loop_has_torch_no_grad": None,
        "local_seed_source_available": False,
        "local_seed_mentions_random": None,
        "local_seed_mentions_numpy": None,
        "local_seed_mentions_torch": None,
    }
    try:
        src = inspect.getsource(type(exp)._evaluation_loop)
        info["eval_loop_source_available"] = True
        info["eval_loop_has_local_seed_decorator"] = "@local_seed" in src
        info["eval_loop_has_torch_no_grad"] = "@torch.no_grad" in src
    except Exception:
        pass
    try:
        from benchmarl import utils as bm_utils

        ls_fn = getattr(bm_utils, "local_seed", None)
        if ls_fn is not None:
            lsrc = inspect.getsource(ls_fn)
            info["local_seed_source_available"] = True
            info["local_seed_mentions_random"] = "random" in lsrc
            info["local_seed_mentions_numpy"] = "numpy" in lsrc or "np." in lsrc
            info["local_seed_mentions_torch"] = "torch" in lsrc
    except Exception:
        pass
    return info


def build_bounded_raw_artifact_bundle(
    exp_folder: Path,
    out_dir: Path,
    bundle_out_path: Path,
    meta_out_path: Path,
    *,
    max_compressed_bytes: int = MAX_RAW_BUNDLE_COMPRESSED_BYTES,
    chunk_chars: int = DEFAULT_RAW_BUNDLE_CHUNK_CHARS,
) -> dict[str, Any]:
    """Deterministically pack raw native CSV, marl-eval JSON, config.pkl, and warnings audit into <=10 MiB tar.gz.

    Never unpickles config.pkl or executes any collected file. Explicitly excludes weight checkpoints (.pt/.pth).
    """
    if chunk_chars <= 0 or chunk_chars > 3072 or (chunk_chars % 4) != 0:
        raise ValueError(f"chunk_chars must be a positive multiple of 4 <= 3072; got {chunk_chars}")

    included_files: list[tuple[str, Path, str]] = []
    excluded_weights: list[dict[str, Any]] = []

    if exp_folder.is_dir():
        for fp in sorted(exp_folder.rglob("*")):
            if fp.is_dir():
                continue
            if fp.is_symlink():
                raise RuntimeError(f"Refusing symlink inside experiment artifacts: {fp}")
            rel = PurePosixPath(*fp.relative_to(exp_folder).parts)
            rel_str = rel.as_posix()
            low_name = fp.name.lower()
            is_ckpt_dir = any(part.lower() in ("checkpoints", "local_checkpoint") for part in rel.parts)
            if is_ckpt_dir or low_name.endswith(_EXCLUDED_WEIGHT_SUFFIXES):
                excluded_weights.append({
                    "relpath": f"native_experiment/{rel_str}",
                    "bytes": int(fp.stat().st_size),
                    "sha256": sha256_file(fp),
                    "excluded_reason": "weights_excluded_from_log_bundle",
                })
                continue
            if rel_str == "config.pkl":
                included_files.append((f"native_experiment/{rel_str}", fp, "config_pkl"))
            elif low_name.endswith(".json"):
                included_files.append((f"native_experiment/{rel_str}", fp, "marl_eval_json"))
            elif low_name.endswith(".csv"):
                included_files.append((f"native_experiment/{rel_str}", fp, "native_csv"))

    # Also catalog any local fallback checkpoints in out_dir/local_checkpoint
    local_ckpt_dir = out_dir / "local_checkpoint"
    if local_ckpt_dir.is_dir():
        for fp in sorted(local_ckpt_dir.rglob("*")):
            if fp.is_file() and not fp.is_symlink():
                rel = PurePosixPath(*fp.relative_to(out_dir).parts).as_posix()
                excluded_weights.append({
                    "relpath": rel,
                    "bytes": int(fp.stat().st_size),
                    "sha256": sha256_file(fp),
                    "excluded_reason": "weights_excluded_from_log_bundle",
                })

    warn_jsonl = out_dir / "warnings_audit.jsonl"
    if warn_jsonl.is_file() and not warn_jsonl.is_symlink():
        included_files.append(("audit/warnings_audit.jsonl", warn_jsonl, "warnings_audit"))

    included_files.sort(key=lambda item: item[0])
    excluded_weights.sort(key=lambda item: item["relpath"])

    file_entries: list[dict[str, Any]] = []
    uncompressed_total = 0
    for arcname, fp, cat in included_files:
        raw = fp.read_bytes()
        uncompressed_total += len(raw)
        file_entries.append({
            "relpath": arcname,
            "category": cat,
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        })

    manifest_obj = {
        "schema_version": "benchmarl_native26_full3m_raw_artifact_manifest_v1",
        "files": file_entries,
        "excluded_weights": excluded_weights,
        "unpickle_required": False,
        "execution_required": False,
    }
    manifest_bytes = (json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")

    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, compresslevel=9, mtime=0) as gzf:
        with tarfile.open(fileobj=gzf, mode="w", format=tarfile.PAX_FORMAT) as tf:
            m_ti = tarfile.TarInfo(name="raw_artifact_manifest.json")
            m_ti.size = len(manifest_bytes)
            m_ti.mode = 0o644
            m_ti.mtime = 0
            m_ti.uid = 0
            m_ti.gid = 0
            m_ti.uname = ""
            m_ti.gname = ""
            tf.addfile(m_ti, io.BytesIO(manifest_bytes))
            for arcname, fp, _ in included_files:
                data = fp.read_bytes()
                ti = tarfile.TarInfo(name=arcname)
                ti.size = len(data)
                ti.mode = 0o644
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                tf.addfile(ti, io.BytesIO(data))

    gz_bytes = gz_buf.getvalue()
    comp_bytes = len(gz_bytes)
    comp_sha = sha256_bytes(gz_bytes)
    within_cap = comp_bytes <= int(max_compressed_bytes)

    b64_len = ((comp_bytes + 2) // 3) * 4
    chunk_count = (b64_len + chunk_chars - 1) // chunk_chars if b64_len > 0 else 0

    meta = {
        "schema_version": "benchmarl_native26_full3m_raw_bundle_meta_v1",
        "encoding": "tar.gz+base64",
        "max_compressed_bytes": int(max_compressed_bytes),
        "compressed_bytes": comp_bytes,
        "compressed_sha256": comp_sha,
        "within_10mib_cap": within_cap,
        "uncompressed_raw_files_bytes": uncompressed_total,
        "manifest_bytes": len(manifest_bytes),
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "base64_chars": b64_len,
        "chunk_chars": int(chunk_chars),
        "chunk_count": int(chunk_count),
        "included_file_count": len(file_entries),
        "included_files": file_entries,
        "excluded_weights_count": len(excluded_weights),
        "excluded_weights": excluded_weights,
        "counts_by_category": {
            "config_pkl": sum(1 for f in file_entries if f["category"] == "config_pkl"),
            "marl_eval_json": sum(1 for f in file_entries if f["category"] == "marl_eval_json"),
            "native_csv": sum(1 for f in file_entries if f["category"] == "native_csv"),
            "warnings_audit": sum(1 for f in file_entries if f["category"] == "warnings_audit"),
        },
    }

    bundle_out_path.parent.mkdir(parents=True, exist_ok=True)
    if within_cap:
        bundle_out_path.write_bytes(gz_bytes)
    meta_out_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def format_raw_bundle_log_chunks(
    bundle_bytes: bytes,
    meta: dict[str, Any],
    *,
    chunk_chars: int = DEFAULT_RAW_BUNDLE_CHUNK_CHARS,
) -> list[str]:
    """Format compressed raw artifact bundle into bounded ~3 KiB base64 chunks between explicit log markers."""
    if len(bundle_bytes) > MAX_RAW_BUNDLE_COMPRESSED_BYTES:
        raise RuntimeError(f"Raw bundle exceeds 10 MiB cap: {len(bundle_bytes)} bytes")
    if chunk_chars <= 0 or chunk_chars > 3072 or (chunk_chars % 4) != 0:
        raise ValueError(f"Invalid chunk_chars={chunk_chars}")
    actual_sha = sha256_bytes(bundle_bytes)
    if actual_sha != meta.get("compressed_sha256") or len(bundle_bytes) != int(meta.get("compressed_bytes", -1)):
        raise RuntimeError("Raw bundle bytes do not match metadata SHA-256/length")

    b64 = base64.b64encode(bundle_bytes).decode("ascii")
    chunks = [b64[i : i + chunk_chars] for i in range(0, len(b64), chunk_chars)]
    total = len(chunks)
    header = {
        "schema_version": "benchmarl_native26_full3m_raw_bundle_header_v1",
        "encoding": "tar.gz+base64",
        "compressed_bytes": len(bundle_bytes),
        "compressed_sha256": actual_sha,
        "chunk_chars": chunk_chars,
        "chunk_count": total,
        "included_file_count": int(meta["included_file_count"]),
    }
    lines = [
        RAW_BUNDLE_BEGIN_MARKER,
        json.dumps(header, sort_keys=True),
        RAW_BUNDLE_DATA_BEGIN_MARKER,
    ]
    for idx, ch in enumerate(chunks, start=1):
        lines.append(f"B64CHUNK {idx:05d}/{total:05d} {ch}")
    lines.append(RAW_BUNDLE_DATA_END_MARKER)
    lines.append(RAW_BUNDLE_END_MARKER)
    return lines


class _RssCapExceeded(RuntimeError):
    """Raised immediately if container process VmHWM exceeds the hard RSS cap."""


class Full3MTelemetryCallback:
    """Top-level pickleable BenchMARL Callback for full 3.0M matched buggy native run.

    Implements all 5 BenchMARL Callback hooks (`on_setup`, `on_batch_collected`, `on_train_step`,
    `on_train_end`, `on_evaluation_end`) and excludes the live `experiment` back-reference during
    `pickle.dump(self.callbacks, f)` in `Experiment._setup_name()`.
    """

    def __init__(
        self,
        *,
        rss_cap_mib: float = MAX_RSS_CAP_MIB,
        heartbeat_every: int = 10,
        periodic_stride: int = 20,
    ) -> None:
        self.experiment: Any = None
        self.rss_cap_mib = float(rss_cap_mib)
        self.heartbeat_every = int(heartbeat_every)
        self.periodic_stride = int(periodic_stride)

        self.setup_telemetry: dict[str, Any] = {}
        self.periodic_iter_records: list[dict[str, Any]] = []
        self.eval_records: list[dict[str, Any]] = []
        self.eval_isolation_records: list[dict[str, Any]] = []

        self.iterations_completed = 0
        self.total_frames_seen = 0
        self.total_updates_seen = 0
        self.finite_loss_iters = 0
        self.finite_param_iters = 0
        self.first_nonfinite_iter: int | None = None
        self.last_loss_param_sha256: str | None = None
        self.iter_times_s: list[float] = []
        self.collect_times_s: list[float] = []
        self.train_times_s: list[float] = []
        self.peak_rss_mib_seen: float = 0.0
        self.peak_hwm_mib_seen: float = 0.0
        self.rss_cap_tripped = False

        self._run_start_mono = 0.0
        self._cur_iter_start = 0.0
        self._cur_collect_end = 0.0
        self._cur_rec: dict[str, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["experiment"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _track_mem(self, mem: dict[str, float | None]) -> None:
        rss = mem.get("vm_rss_mib")
        hwm = mem.get("vm_hwm_mib")
        if rss is not None and rss > self.peak_rss_mib_seen:
            self.peak_rss_mib_seen = rss
        if hwm is not None and hwm > self.peak_hwm_mib_seen:
            self.peak_hwm_mib_seen = hwm
        if hwm is not None and hwm > self.rss_cap_mib:
            self.rss_cap_tripped = True
            raise _RssCapExceeded(f"VmHWM {hwm} MiB exceeded hard cap {self.rss_cap_mib} MiB")

    def on_setup(self) -> None:
        import torch

        exp = self.experiment
        assert exp.continuous_actions is False
        group = next(iter(exp.group_map.keys()))
        n_agents = len(exp.group_map[group])
        n_actions = int(exp.action_spec[group, "action"].space.n)
        if n_agents != EXPECTED_N_AGENTS or n_actions != EXPECTED_N_ACTIONS:
            raise RuntimeError(
                f"Expected VMAS balance n_agents={EXPECTED_N_AGENTS}, n_actions={EXPECTED_N_ACTIONS}; "
                f"got n_agents={n_agents}, n_actions={n_actions}"
            )
        loss_mod = exp.losses[group]
        init_loss_sha, init_loss_fin = _module_param_hash_and_finite(loss_mod)
        init_policy_sha, init_policy_fin = _module_param_hash_and_finite(exp.policy)

        norm_or_dropout_types = (
            torch.nn.modules.batchnorm._BatchNorm,
            torch.nn.modules.dropout._DropoutNd,
        )
        policy_has_norm_or_dropout = any(isinstance(m, norm_or_dropout_types) for m in exp.policy.modules())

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

        expected_width = n_actions
        coupled_width_verified = (
            expected_width == EXPECTED_COUPLED_CRITIC_WIDTH
            and q_spec_shape == [EXPECTED_COUPLED_CRITIC_WIDTH]
            and q_last_linear_out == EXPECTED_COUPLED_CRITIC_WIDTH
        )
        if not coupled_width_verified:
            raise RuntimeError(
                f"Expected coupled critic width {EXPECTED_COUPLED_CRITIC_WIDTH}; "
                f"got spec={q_spec_shape!r}, linear={q_last_linear_out!r}"
            )

        mem_setup = _read_proc_mem_mib()
        self._track_mem(mem_setup)
        self.setup_telemetry.update({
            "group": group,
            "n_agents": n_agents,
            "n_actions": n_actions,
            "expected_coupled_critic_width": expected_width,
            "q_spec_shape_probe": q_spec_shape,
            "q_last_linear_out_features": q_last_linear_out,
            "coupled_critic_width_verified": coupled_width_verified,
            "policy_has_norm_or_dropout": policy_has_norm_or_dropout,
            "off_policy_init_random_frames": int(exp.config.off_policy_init_random_frames),
            "off_policy_collected_frames_per_batch": int(exp.config.off_policy_collected_frames_per_batch),
            "off_policy_n_optimizer_steps": int(exp.config.off_policy_n_optimizer_steps),
            "off_policy_train_batch_size": int(exp.config.off_policy_train_batch_size),
            "off_policy_memory_size": int(exp.config.off_policy_memory_size),
            "max_n_frames": int(exp.config.max_n_frames) if exp.config.max_n_frames is not None else None,
            "max_n_iters": int(exp.config.max_n_iters) if exp.config.max_n_iters is not None else None,
            "evaluation_interval": int(exp.config.evaluation_interval),
            "evaluation_episodes": int(exp.config.evaluation_episodes),
            "evaluation_deterministic_actions": bool(exp.config.evaluation_deterministic_actions),
            "evaluation_static": bool(getattr(exp.config, "evaluation_static", False)),
            "init_loss_module_param_sha256": init_loss_sha,
            "init_loss_module_params_finite": init_loss_fin,
            "init_policy_param_sha256": init_policy_sha,
            "init_policy_params_finite": init_policy_fin,
            "mem_after_setup": mem_setup,
        })
        now = time.monotonic()
        self._run_start_mono = now
        self._cur_iter_start = now

    def on_batch_collected(self, batch: Any) -> None:
        t_now = time.monotonic()
        exp = self.experiment
        self._cur_collect_end = t_now
        collect_s = round(t_now - self._cur_iter_start, 4)
        self._cur_rec = {
            "iter_index_0based": int(exp.n_iters_performed),
            "total_frames": int(exp.total_frames),
            "collected_frames": int(batch.numel()),
            "collection_s": collect_s,
        }

    def on_train_step(self, batch: Any, group: str) -> Any:
        return None

    def on_train_end(self, training_td: Any, group: str) -> None:
        import torch

        t_now = time.monotonic()
        exp = self.experiment
        iter_idx = int(exp.n_iters_performed)
        total_frames = int(exp.total_frames)
        train_s = round(t_now - self._cur_collect_end, 4)
        iter_s = round(t_now - self._cur_iter_start, 4)

        compact_means: dict[str, float | None] = {}
        all_losses_finite = True
        updates_this_iter = 0
        for key in training_td.keys(include_nested=True, leaves_only=True):
            kname = "/".join(key) if isinstance(key, tuple) else str(key)
            tens = training_td.get(key).detach().cpu().float().reshape(-1)
            fin = bool(torch.isfinite(tens).all().item()) and tens.numel() > 0
            if not fin:
                all_losses_finite = False
            if kname == "loss_qvalue":
                updates_this_iter = int(tens.numel())
            compact_means[kname] = _finite_or_none(tens.mean().item(), 6) if fin else None

        for req_k in ("loss_actor", "loss_qvalue", "loss_alpha"):
            if req_k not in compact_means or compact_means[req_k] is None:
                all_losses_finite = False

        loss_sha, loss_fin = _module_param_hash_and_finite(exp.losses[group])
        mem_train = _read_proc_mem_mib()
        self._track_mem(mem_train)

        self.iterations_completed += 1
        self.total_frames_seen = total_frames
        self.total_updates_seen += updates_this_iter
        self.last_loss_param_sha256 = loss_sha
        if all_losses_finite:
            self.finite_loss_iters += 1
        if loss_fin:
            self.finite_param_iters += 1
        if (not all_losses_finite or not loss_fin) and self.first_nonfinite_iter is None:
            self.first_nonfinite_iter = iter_idx

        self.collect_times_s.append(float(self._cur_rec["collection_s"]))
        self.train_times_s.append(train_s)
        self.iter_times_s.append(iter_s)

        if should_record_periodic_iter(iter_idx, EXPECTED_ITERS, self.periodic_stride):
            rec = {
                "iter_index_0based": iter_idx,
                "total_frames": total_frames,
                "collected_frames": int(self._cur_rec["collected_frames"]),
                "updates": updates_this_iter,
                "collection_s": float(self._cur_rec["collection_s"]),
                "train_updates_s": train_s,
                "iter_collect_plus_train_s": iter_s,
                "loss_actor_mean": compact_means.get("loss_actor"),
                "loss_qvalue_mean": compact_means.get("loss_qvalue"),
                "loss_alpha_mean": compact_means.get("loss_alpha"),
                "alpha_mean": compact_means.get("alpha"),
                "entropy_mean": compact_means.get("entropy"),
                "grad_norm_actor_mean": compact_means.get("grad_norm_loss_actor"),
                "grad_norm_qvalue_mean": compact_means.get("grad_norm_loss_qvalue"),
                "grad_norm_alpha_mean": compact_means.get("grad_norm_loss_alpha"),
                "all_losses_finite": all_losses_finite,
                "loss_module_params_finite": loss_fin,
                "loss_module_param_sha256": loss_sha,
                "vm_rss_mib": mem_train.get("vm_rss_mib"),
                "vm_hwm_mib": mem_train.get("vm_hwm_mib"),
            }
            self.periodic_iter_records.append(rec)

        iter_1based = iter_idx + 1
        if iter_idx == 0 or iter_1based == EXPECTED_ITERS or (self.heartbeat_every > 0 and (iter_1based % self.heartbeat_every) == 0):
            elapsed_s = round(t_now - self._run_start_mono, 1)
            print(
                f"[HEARTBEAT] iter={iter_1based}/{EXPECTED_ITERS} frames={total_frames}/{LOCKED_MAX_FRAMES} "
                f"elapsed_s={elapsed_s} iter_s={iter_s:.2f} "
                f"loss_q={compact_means.get('loss_qvalue')} loss_pi={compact_means.get('loss_actor')} "
                f"alpha={compact_means.get('alpha')} rss_mib={mem_train.get('vm_rss_mib')} "
                f"hwm_mib={mem_train.get('vm_hwm_mib')} finite={all_losses_finite and loss_fin}",
                flush=True,
            )

        self._cur_iter_start = time.monotonic()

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
            ep_r = float(rew.detach().cpu().float().sum(dim=0).mean().item())
            c_r = _finite_or_none(ep_r, 6)
            if c_r is None:
                all_fin = False
            ep_rets.append(c_r)
            ep_lens.append(int(rew.shape[0]))
        vals = [x for x in ep_rets if x is not None]
        mem_eval = _read_proc_mem_mib()
        self._track_mem(mem_eval)
        self.eval_records.append({
            "checkpoint_index_1based": len(self.eval_records) + 1,
            "iter_index_0based": int(exp.n_iters_performed),
            "total_frames": int(exp.total_frames),
            "n_eval_episodes": len(rollouts),
            "eval_elapsed_s": eval_s,
            "episode_returns": ep_rets,
            "episode_lengths": ep_lens,
            "mean_episode_return": _finite_or_none(sum(vals) / len(vals), 6) if all_fin and vals else None,
            "returns_all_finite": all_fin,
            "vm_rss_mib": mem_eval.get("vm_rss_mib"),
            "vm_hwm_mib": mem_eval.get("vm_hwm_mib"),
        })
        self._cur_iter_start = time.monotonic()

    def attach_eval_isolation_audit(self, audit: dict[str, Any]) -> None:
        self.eval_isolation_records.append(audit)
        if self.eval_records:
            rec = self.eval_records[-1]
            rec["eval_isolation"] = audit
            print(
                f"[EVAL] ckpt={rec['checkpoint_index_1based']}/{len(EXPECTED_EVAL_FRAMES)} "
                f"iter={rec['iter_index_0based'] + 1}/{EXPECTED_ITERS} "
                f"frames={rec['total_frames']}/{LOCKED_MAX_FRAMES} "
                f"mean_ret={rec['mean_episode_return']} eval_s={rec['eval_elapsed_s']} "
                f"native_rng_perturbed=py:{audit['native_eval_perturbed_py_rng']},"
                f"np:{audit['native_eval_perturbed_np_rng']},torch:{audit['native_eval_perturbed_torch_rng']} "
                f"guard_ok={audit['eval_isolation_ok']} hwm_mib={rec['vm_hwm_mib']}",
                flush=True,
            )


def _summarize_eval_isolation(
    source_audit: dict[str, Any],
    records: list[dict[str, Any]],
    expected_count: int,
) -> dict[str, Any]:
    return {
        "source_inspection": source_audit,
        "audited_eval_checkpoints": len(records),
        "expected_eval_checkpoints": expected_count,
        "all_evals_audited": len(records) == expected_count,
        "all_separate_test_env_verified": bool(records) and all(r["separate_test_env_verified"] for r in records),
        "native_eval_perturbed_py_rng_count": sum(1 for r in records if r["native_eval_perturbed_py_rng"]),
        "native_eval_perturbed_np_rng_count": sum(1 for r in records if r["native_eval_perturbed_np_rng"]),
        "native_eval_perturbed_torch_rng_count": sum(1 for r in records if r["native_eval_perturbed_torch_rng"]),
        "all_post_guard_rng_preserved": bool(records) and all(
            r["post_guard_py_rng_preserved"] and r["post_guard_np_rng_preserved"] and r["post_guard_torch_rng_preserved"]
            for r in records
        ),
        "all_policy_param_sha_invariant": bool(records) and all(r["policy_param_sha_invariant"] for r in records),
        "all_loss_param_sha_invariant": bool(records) and all(r["loss_param_sha_invariant"] for r in records),
        "all_training_modes_restored": bool(records) and all(
            r["policy_training_modes_restored"] and r["loss_training_modes_restored"] for r in records
        ),
        "all_collector_frames_unchanged": bool(records) and all(
            r["collector_frames_unchanged"] and r["train_env_identity_unchanged"] for r in records
        ),
        "eval_isolation_passed": bool(
            len(records) == expected_count and all(r["eval_isolation_ok"] for r in records)
        ),
    }


def classify_buggy_pilot(eval_records: list[dict[str, Any]], integrity_passed: bool) -> dict[str, Any]:
    result = {"primary_metric": "final_5_eval_mean", "fixed_final_5_eval_mean": str(FIXED_FINAL_FIVE),
              "gap_min_inclusive": str(PILOT_GAP_MIN), "buggy_max_exclusive": str(BUGGY_FINAL_FIVE_MAX_EXCLUSIVE),
              "outcome": "NOT_EVALUATED_INTEGRITY_FAILURE", "evidence_scope": "single_seed_pilot_only",
              "paired_randomness": False, "posthoc_retuning_allowed": False}
    if not integrity_passed:
        return result
    health = evaluate_full3m_health_gates(eval_records)
    if not all(health[k] for k in ("exact_eval_frames_match", "all_eval_returns_finite", "all_eval_episode_counts_eq_10")):
        raise RuntimeError("Cannot classify incomplete/nonfinite pilot records as integrity-passed")
    means = [Decimal(str(r["mean_episode_return"])) for r in eval_records]
    final_five = sum(means[-5:]) / Decimal(5)
    gap = FIXED_FINAL_FIVE - final_five
    frames = [int(r["total_frames"]) for r in eval_records]
    auc = sum((means[i] + means[i-1]) * Decimal(frames[i]-frames[i-1]) / Decimal(2)
              for i in range(1, len(means)))
    lengths = [length for r in eval_records for length in r["episode_lengths"]]
    if len(lengths) != len(EXPECTED_EVAL_FRAMES) * EXPECTED_EVAL_EPISODES:
        raise RuntimeError("Incomplete episode lengths for secondary pilot metric")
    result.update({"buggy_final_5_eval_mean": str(final_five), "fixed_minus_buggy": str(gap),
                   "outcome": "LARGE_GAP_PILOT_ONLY" if gap >= PILOT_GAP_MIN and final_five < BUGGY_FINAL_FIVE_MAX_EXCLUSIVE
                   else "INCONCLUSIVE_CURRENT_RECIPE_NULL",
                   "secondary": {"trapezoid_auc_return_frames": str(auc),
                     "auc_frames_start": frames[0], "auc_frames_end": frames[-1],
                     "auc_normalized_by_frame_span": str(auc / Decimal(frames[-1]-frames[0])),
                     "first_checkpoint_mean_ge_50_frames": next((f for f,m in zip(frames,means) if m >= 50), None),
                     "episodes_shorter_than_100": sum(int(x) < 100 for x in lengths),
                     "total_eval_episodes": len(lengths)}})
    return result


def buggy_execution_status(integrity_passed: bool) -> tuple[str, int]:
    return ("PASS_FULL3M_BUGGY_INTEGRITY", 0) if integrity_passed else ("FAIL_INFRA_OR_INTEGRITY", 1)


def original_expansion_lambda(source_text: str) -> Any:
    """Extract only the pinned upstream expansion expression; no training forward pass."""
    tree = ast.parse(source_text)
    methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "get_discrete_value_module"]
    if len(methods) != 1:
        raise RuntimeError("Expected one get_discrete_value_module in verified upstream source")
    expected = ast.parse("lambda value: value.unsqueeze(-2).expand(*value.shape[:-1], n_agents, n_actions)", mode="eval").body
    matches = [n for n in ast.walk(methods[0]) if isinstance(n, ast.Lambda)
               and ast.dump(n, include_attributes=False) == ast.dump(expected, include_attributes=False)]
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one original shared-agent Q expansion lambda")
    expression = ast.fix_missing_locations(ast.Expression(body=matches[0]))
    return eval(compile(expression, "<verified-upstream-Q-expansion>", "eval"),
                {"__builtins__": {}, "n_agents": EXPECTED_N_AGENTS, "n_actions": EXPECTED_N_ACTIONS})


def probe_original_q_expansion(torch_module: Any, source_path: Path) -> dict[str, Any]:
    transform = original_expansion_lambda(source_path.read_text(encoding="utf-8"))
    before = torch_module.get_rng_state().clone()
    values = torch_module.arange(18, dtype=torch_module.float32).reshape(2, EXPECTED_N_ACTIONS)
    expanded = transform(values)
    same = tuple(expanded.shape) == (2, EXPECTED_N_AGENTS, EXPECTED_N_ACTIONS) and all(
        torch_module.equal(expanded[:, i, :], values) for i in range(EXPECTED_N_AGENTS))
    rng_unchanged = torch_module.equal(before, torch_module.get_rng_state())
    if not same or not rng_unchanged or not bool(torch_module.isfinite(expanded).all().item()):
        raise RuntimeError("Original Q expansion did not share identical finite per-agent values without RNG changes")
    return {"source_sha256": sha256_file(source_path), "probe": "actual_upstream_expand_lambda_arange_no_forward",
            "input_shape": [2, 9], "output_shape": list(expanded.shape),
            "all_agent_q_vectors_identical": same, "torch_rng_unchanged": rng_unchanged}


def runtime_provenance(bm_tree: Path, deps: dict[str, Any], protocol_path: Path) -> dict[str, Any]:
    cpu_model = "unavailable"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    yaml_pins = {}
    for rel, pin in deps["upstream_benchmarl"]["pinned_source_file_sha256"].items():
        if rel.endswith(".yaml"):
            actual = sha256_file(bm_tree / rel)
            if actual != pin["sha256"]:
                raise RuntimeError("Pinned native configuration YAML changed: " + rel)
            yaml_pins[rel] = actual
    metadata = Path(__file__).with_name("workflow_provenance.json")
    return {"github": {k: os.environ.get(k, "unavailable") for k in
                       ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA", "GITHUB_WORKFLOW_REF", "GITHUB_WORKFLOW_SHA")},
            "cpu_model": cpu_model, "numpy_version": str(getattr(sys.modules.get("numpy"), "__version__", "unavailable")),
            "native_yaml_sha256": yaml_pins, "runner_sha256": sha256_file(Path(__file__)),
            "comparison_protocol_sha256": sha256_file(protocol_path),
            "workflow_and_helper_verification": json.loads(metadata.read_text()) if metadata.is_file() else "unavailable"}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Offline BenchMARL native Torch 2.6 matched buggy full 3.0M runner (seed=1 locked)"
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=LOCKED_MAX_FRAMES)
    ap.add_argument("--seed", type=int, default=LOCKED_SEED)
    ap.add_argument("--rss-cap-mib", type=float, default=MAX_RSS_CAP_MIB)
    ap.add_argument("--heartbeat-every", type=int, default=10)
    ap.add_argument("--raw-bundle-max-bytes", type=int, default=MAX_RAW_BUNDLE_COMPRESSED_BYTES)
    ap.add_argument("--raw-bundle-chunk-chars", type=int, default=DEFAULT_RAW_BUNDLE_CHUNK_CHARS)
    args = ap.parse_args()

    if int(args.max_frames) != LOCKED_MAX_FRAMES:
        raise RuntimeError(f"Full 3.0M run strictly locks max_frames={LOCKED_MAX_FRAMES}; got {args.max_frames}")
    if int(args.seed) != LOCKED_SEED:
        raise RuntimeError(f"Full 3.0M run strictly locks seed={LOCKED_SEED} (matches completed fixed seed=1; seed0 was timing-only); got {args.seed}")
    if not (0.0 < float(args.rss_cap_mib) <= MAX_RSS_CAP_MIB):
        raise RuntimeError(f"rss_cap_mib must be in (0, {MAX_RSS_CAP_MIB}]; got {args.rss_cap_mib}")
    if not (0 < int(args.raw_bundle_max_bytes) <= MAX_RAW_BUNDLE_COMPRESSED_BYTES):
        raise RuntimeError(f"raw_bundle_max_bytes must be <= {MAX_RAW_BUNDLE_COMPRESSED_BYTES}")

    t_wall0 = time.monotonic()
    deps = json.loads(args.manifest.read_text(encoding="utf-8"))
    img = deps["official_image"]
    bm = deps["upstream_benchmarl"]
    patch_spec = bm["minimal_coupled_2line_fix"]
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol["primary"] != {"fixed_final_5_eval_mean": str(FIXED_FINAL_FIVE),
                              "gap_min_inclusive": str(PILOT_GAP_MIN),
                              "buggy_max_exclusive": str(BUGGY_FINAL_FIVE_MAX_EXCLUSIVE)}:
        raise RuntimeError("Comparison protocol differs from pre-frozen runner thresholds")

    work_dir = args.work_dir.resolve()
    pysite_dir = work_dir / "pysite"
    bm_tree = work_dir / "benchmarl_buggy_src"
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    warn_jsonl = out_dir / "warnings_audit.jsonl"
    warn_jsonl.write_text("", encoding="utf-8")

    # Fail-closed check: exact unmodified upstream file, including original comments.
    masac_p = bm_tree / patch_spec["target_relpath"]
    if (masac_p.is_symlink() or not masac_p.is_file() or masac_p.stat().st_size != patch_spec["orig_bytes"]
            or sha256_file(masac_p) != patch_spec["orig_sha256"]):
        raise RuntimeError(f"Expected exact unmodified masac.py sha256={patch_spec['orig_sha256']}")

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
    assert masac_origin == masac_p.resolve(), f"Unexpected Masac import: {masac_origin}"
    assert sha256_file(masac_origin) == patch_spec["orig_sha256"]
    shared_q_probe = probe_original_q_expansion(torch, masac_origin)

    # Native BenchMARL YAML config adapter (zero invented training defaults)
    exp_cfg = ExperimentConfig.get_from_yaml()
    assert int(exp_cfg.off_policy_init_random_frames) == 0
    assert int(exp_cfg.off_policy_collected_frames_per_batch) == EXPECTED_FRAMES_PER_ITER
    assert int(exp_cfg.off_policy_n_optimizer_steps) == EXPECTED_UPDATES_PER_ITER
    assert int(exp_cfg.off_policy_train_batch_size) == 128
    assert int(exp_cfg.off_policy_memory_size) == 1_000_000
    assert bool(exp_cfg.evaluation) is True
    assert int(exp_cfg.evaluation_interval) == EXPECTED_EVAL_INTERVAL
    assert int(exp_cfg.evaluation_episodes) == EXPECTED_EVAL_EPISODES
    assert bool(exp_cfg.evaluation_deterministic_actions) is True

    exp_cfg.sampling_device = "cpu"
    exp_cfg.train_device = "cpu"
    exp_cfg.buffer_device = "cpu"
    exp_cfg.prefer_continuous_actions = False
    exp_cfg.render = False
    exp_cfg.loggers = ["csv"]
    exp_cfg.create_json = True
    exp_cfg.max_n_frames = LOCKED_MAX_FRAMES
    exp_cfg.max_n_iters = None
    native_log_dir = out_dir / "benchmarl_native_logs"
    native_log_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg.save_folder = str(native_log_dir)
    exp_cfg.checkpoint_interval = 0

    # Maintain compact state checkpoint locally inside container (excluding 1M replay buffer and excluded from log export)
    native_exclude_buf_supported = hasattr(exp_cfg, "exclude_buffer_from_checkpoint")
    if native_exclude_buf_supported:
        exp_cfg.exclude_buffer_from_checkpoint = True
        exp_cfg.checkpoint_at_end = True
    else:
        exp_cfg.checkpoint_at_end = False

    algo_cfg = MasacConfig.get_from_yaml()
    assert algo_cfg.share_param_critic is True
    task = VmasTask.BALANCE.get_from_yaml()
    model_cfg = MlpConfig.get_from_yaml()
    critic_model_cfg = MlpConfig.get_from_yaml()

    cb = Full3MTelemetryCallback(
        rss_cap_mib=float(args.rss_cap_mib),
        heartbeat_every=int(args.heartbeat_every),
    )
    exp = Experiment(
        task=task,
        algorithm_config=algo_cfg,
        model_config=model_cfg,
        critic_model_config=critic_model_cfg,
        seed=LOCKED_SEED,
        config=exp_cfg,
        callbacks=[cb],
    )

    # Install runtime held-out eval isolation audit & guard AFTER config.pkl creation and BEFORE exp.run()
    group = cb.setup_telemetry["group"]
    eval_source_audit = _inspect_native_eval_source(exp)
    orig_eval_loop = exp._evaluation_loop
    exp._evaluation_loop = create_guarded_eval_wrapper(
        orig_eval_loop,
        policy=exp.policy,
        loss_module=exp.losses[group],
        collector=exp.collector,
        test_env=exp.test_env,
        on_audit_record=cb.attach_eval_isolation_audit,
    )

    phase_box[0] = "train"
    t_run0 = time.monotonic()
    run_error: str | None = None
    try:
        exp.run()
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        try:
            exp.close()
        except Exception:
            pass
    run_elapsed_s = round(time.monotonic() - t_run0, 3)
    phase_box[0] = "postprocess"

    # If native exclude_buffer_from_checkpoint was unavailable, persist compact state dict locally (excluding replay buffer)
    local_ckpt_mode = "native_exclude_buffer_checkpoint_at_end" if native_exclude_buf_supported else "local_state_dict_fallback"
    if not native_exclude_buf_supported and run_error is None:
        local_ckpt_dir = out_dir / "local_checkpoint"
        local_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "seed": LOCKED_SEED,
                "total_frames": int(cb.total_frames_seen),
                "policy_state_dict": exp.policy.state_dict(),
                "loss_state_dict": exp.losses[group].state_dict(),
            },
            local_ckpt_dir / "final_policy_and_loss_state.pt",
        )

    exp_folder = Path(exp.folder_name)
    config_pkl_p = exp_folder / "config.pkl"
    marl_eval_p = exp_folder / f"{exp.name}.json"
    native_config_pkl_exists = config_pkl_p.is_file() and config_pkl_p.stat().st_size > 0
    marl_eval_check = verify_marl_eval_json(marl_eval_p, cb.eval_records)
    csv_files = sorted(p for p in exp_folder.rglob("*.csv") if p.is_file() and not p.is_symlink())
    native_csv_nonempty = bool(csv_files) and all(p.stat().st_size > 0 for p in csv_files)

    # Build bounded <=10 MiB raw artifact tar.gz bundle (native CSV + marl-eval JSON + config.pkl + warnings_audit)
    raw_bundle_path = out_dir / "raw_artifacts_bundle.tar.gz"
    raw_meta_path = out_dir / "raw_artifacts_bundle_meta.json"
    raw_bundle_meta = build_bounded_raw_artifact_bundle(
        exp_folder=exp_folder,
        out_dir=out_dir,
        bundle_out_path=raw_bundle_path,
        meta_out_path=raw_meta_path,
        max_compressed_bytes=int(args.raw_bundle_max_bytes),
        chunk_chars=int(args.raw_bundle_chunk_chars),
    )

    health_gates = evaluate_full3m_health_gates(cb.eval_records)
    eval_isolation_summary = _summarize_eval_isolation(
        eval_source_audit, cb.eval_isolation_records, len(EXPECTED_EVAL_FRAMES)
    )

    final_mem = _read_proc_mem_mib()
    peak_hwm = final_mem.get("vm_hwm_mib")
    if peak_hwm is None and cb.peak_hwm_mib_seen > 0.0:
        peak_hwm = cb.peak_hwm_mib_seen
    rss_le_cap = (not cb.rss_cap_tripped) and (peak_hwm is not None) and (peak_hwm <= float(args.rss_cap_mib))

    benign_w = [w for w in captured_warnings if w["classification"] == "benign_gym_vmas_or_third_party_deprecation"]
    sci_w = [w for w in captured_warnings if w["classification"] == "scientific_or_hint_warning"]
    warnings_ok = len(sci_w) == 0

    weights_changed = bool(
        cb.last_loss_param_sha256 is not None
        and cb.last_loss_param_sha256 != cb.setup_telemetry.get("init_loss_module_param_sha256")
    )
    all_iters_finite = bool(
        cb.setup_telemetry.get("init_loss_module_params_finite") is True
        and cb.setup_telemetry.get("init_policy_params_finite") is True
        and cb.iterations_completed == EXPECTED_ITERS
        and cb.finite_loss_iters == EXPECTED_ITERS
        and cb.finite_param_iters == EXPECTED_ITERS
        and cb.first_nonfinite_iter is None
    )

    integrity_checks = {
        "run_completed_without_exception": run_error is None,
        "iterations_eq_500": cb.iterations_completed == EXPECTED_ITERS,
        "total_frames_eq_3000000": cb.total_frames_seen == LOCKED_MAX_FRAMES,
        "total_updates_eq_500000": cb.total_updates_seen == EXPECTED_TOTAL_UPDATES,
        "shared_critic_width_9_verified": bool(cb.setup_telemetry.get("coupled_critic_width_verified")),
        "identical_per_agent_q_probe": bool(shared_q_probe["all_agent_q_vectors_identical"]),
        "weights_changed": weights_changed,
        "all_500_iters_losses_and_params_finite": all_iters_finite,
        "eval_26_checkpoints_exact_and_finite": bool(
            health_gates["exact_eval_frames_match"]
            and health_gates["all_eval_returns_finite"]
            and health_gates["all_eval_episode_counts_eq_10"]
        ),
        "eval_isolation_passed": bool(eval_isolation_summary["eval_isolation_passed"]),
        "native_config_pkl_exists": native_config_pkl_exists,
        "native_marl_eval_json_verified": bool(
            marl_eval_check["exists"]
            and marl_eval_check["valid_json"]
            and marl_eval_check["frames_exact_match"]
            and marl_eval_check["means_match"]
        ),
        "native_csv_files_present": native_csv_nonempty,
        "raw_bundle_within_10mib_cap": bool(raw_bundle_meta["within_10mib_cap"]),
        "warnings_policy_ok": warnings_ok,
        "rss_le_cap": rss_le_cap,
    }
    integrity_passed = all(integrity_checks.values())
    health_passed = bool(health_gates["health_gates_passed"])
    passed = bool(integrity_passed)
    status, exit_code = buggy_execution_status(integrity_passed)
    comparison = classify_buggy_pilot(cb.eval_records, integrity_passed)

    iter_summary = {
        "iterations_completed": cb.iterations_completed,
        "expected_iterations": EXPECTED_ITERS,
        "total_frames": cb.total_frames_seen,
        "expected_total_frames": LOCKED_MAX_FRAMES,
        "total_optimizer_updates": cb.total_updates_seen,
        "expected_total_updates": EXPECTED_TOTAL_UPDATES,
        "finite_loss_iters": cb.finite_loss_iters,
        "finite_param_iters": cb.finite_param_iters,
        "first_nonfinite_iter": cb.first_nonfinite_iter,
        "final_loss_module_param_sha256": cb.last_loss_param_sha256,
        "median_iter_s": round(float(statistics.median(cb.iter_times_s)), 4) if cb.iter_times_s else None,
        "mean_iter_s": round(float(statistics.mean(cb.iter_times_s)), 4) if cb.iter_times_s else None,
        "max_iter_s": round(max(cb.iter_times_s), 4) if cb.iter_times_s else None,
        "total_collect_s": round(sum(cb.collect_times_s), 2),
        "total_train_s": round(sum(cb.train_times_s), 2),
    }

    result = {
        "schema_version": "benchmarl_native26_full3m_buggy_result_v1",
        "status": status,
        "passed": passed,
        "integrity_passed": integrity_passed,
        "health_gates_passed": health_passed,
        "exit_code": exit_code,
        "arm": "buggy_unmodified_upstream_only",
        "buggy_arm_implemented": True,
        "prospective_comparison": comparison,
        "shared_q_probe": shared_q_probe,
        "runtime_provenance": runtime_provenance(bm_tree, deps, args.protocol),
        "initial_sha_comparison": {"fixed": protocol["fixed_reference"]["initial_sha256"],
            "buggy": {"policy": cb.setup_telemetry.get("init_policy_param_sha256"),
                      "loss": cb.setup_telemetry.get("init_loss_module_param_sha256")},
            "paired_randomness": False, "note": "Different head widths consume different initialization draws."},
        "seed": LOCKED_SEED,
        "run_error": run_error,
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
        "setup_telemetry": cb.setup_telemetry,
        "integrity_checks": integrity_checks,
        "health_gates": health_gates,
        "eval_isolation_audit": eval_isolation_summary,
        "iter_summary": iter_summary,
        "periodic_iter_records": cb.periodic_iter_records,
        "eval_records": cb.eval_records,
        "marl_eval_cross_check": marl_eval_check,
        "local_checkpoint_mode": local_ckpt_mode,
        "local_checkpoints": raw_bundle_meta["excluded_weights"],
        "raw_artifacts_export": {
            "compressed_bytes": raw_bundle_meta["compressed_bytes"],
            "compressed_sha256": raw_bundle_meta["compressed_sha256"],
            "max_compressed_bytes": raw_bundle_meta["max_compressed_bytes"],
            "within_10mib_cap": raw_bundle_meta["within_10mib_cap"],
            "uncompressed_raw_files_bytes": raw_bundle_meta["uncompressed_raw_files_bytes"],
            "chunk_chars": raw_bundle_meta["chunk_chars"],
            "chunk_count": raw_bundle_meta["chunk_count"],
            "included_file_count": raw_bundle_meta["included_file_count"],
            "counts_by_category": raw_bundle_meta["counts_by_category"],
            "included_files": raw_bundle_meta["included_files"],
        },
        "memory_final": final_mem,
        "peak_rss_mib_seen": cb.peak_rss_mib_seen,
        "peak_hwm_mib_seen": cb.peak_hwm_mib_seen,
        "rss_cap_mib": float(args.rss_cap_mib),
        "rss_le_cap": rss_le_cap,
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

    res_p = out_dir / "full3m_result.json"
    res_p.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": status,
                "passed": passed,
                "integrity_passed": integrity_passed,
                "health_gates_passed": health_passed,
                "exit_code": exit_code,
                "final_5_eval_mean": health_gates["final_5_eval_mean"],
                "final_eval_mean": health_gates["final_eval_mean"],
                "net_gain_vs_init": health_gates["net_gain_vs_init"],
                "final_3_eval_mean": health_gates["final_3_eval_mean"],
                "peak_eval_mean": health_gates["peak_eval_mean"],
                "raw_bundle_compressed_bytes": raw_bundle_meta["compressed_bytes"],
                "raw_bundle_sha256": raw_bundle_meta["compressed_sha256"],
                "total_wall_s": result["total_wall_s"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
