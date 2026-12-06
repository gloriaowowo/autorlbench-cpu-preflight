"""Minimal offline CPU Torch 2.4.0 preflight probe for official AutoRLBench image.

Generic infrastructure smoke ONLY:
- Zero pip installs, zero network access, zero RL training or task data.
- Prints compact JSON summary to stdout; never dumps environment variables or secrets.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import sys
import time


def _weights_sha256(model) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _cpu_isa_flags() -> dict[str, bool]:
    flags: set[str] = set()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("flags"):
                    _, val = line.split(":", 1)
                    flags.update(val.strip().split())
                    break
    except OSError:
        pass
    return {
        "sse4_2": "sse4_2" in flags,
        "avx": "avx" in flags,
        "avx2": "avx2" in flags,
        "avx512f": "avx512f" in flags,
    }


def _vm_hwm() -> str | None:
    try:
        with open("/proc/self/status", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return line.strip()
    except OSError:
        pass
    return None


def main() -> None:
    if platform.system() != "Linux":
        raise SystemExit(f"FAIL: expected Linux, got {platform.system()!r}")
    if platform.machine() != "x86_64":
        raise SystemExit(f"FAIL: expected x86_64, got {platform.machine()!r}")
    if sys.version_info[:2] != (3, 10):
        raise SystemExit(f"FAIL: expected Python 3.10, got {sys.version.split()[0]!r}")

    t0 = time.perf_counter()
    import torch  # noqa: PLC0415

    import_s = time.perf_counter() - t0
    if not torch.__version__.startswith("2.4.0"):
        raise SystemExit(f"FAIL: expected torch 2.4.0*, got {torch.__version__!r}")
    if torch.cuda.is_available():
        raise SystemExit("FAIL: expected CPU-only container (cuda_available=False)")

    torch.set_num_threads(4)
    torch.manual_seed(0)

    t1 = time.perf_counter()
    a = torch.randn(128, 128, dtype=torch.float32)
    b = torch.randn(128, 128, dtype=torch.float32)
    matmul_checksum = float((a @ b).sum().item())
    matmul_128_s = time.perf_counter() - t1
    if not math.isfinite(matmul_checksum):
        raise SystemExit(f"FAIL: non-finite matmul checksum {matmul_checksum!r}")

    net = torch.nn.Sequential(
        torch.nn.Linear(16, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 4),
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    init_weight_sha256 = _weights_sha256(net)

    x = torch.randn(32, 16, dtype=torch.float32)
    target = torch.zeros(32, 4, dtype=torch.float32)
    losses: list[float] = []
    grad_norms: list[float] = []

    t2 = time.perf_counter()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        mu = net(x)
        dist = torch.distributions.Normal(mu, torch.ones_like(mu))
        loss = (-dist.log_prob(target)).mean()
        loss.backward()
        sq_norm = 0.0
        for p in net.parameters():
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise SystemExit("FAIL: missing or non-finite gradient")
            sq_norm += float(p.grad.detach().pow(2).sum().item())
        grad_norm = math.sqrt(sq_norm)
        opt.step()
        for p in net.parameters():
            if not torch.isfinite(p.detach()).all():
                raise SystemExit("FAIL: non-finite updated weight")
        loss_val = float(loss.item())
        if not (math.isfinite(loss_val) and math.isfinite(grad_norm)):
            raise SystemExit("FAIL: non-finite loss or grad_norm")
        losses.append(round(loss_val, 6))
        grad_norms.append(round(grad_norm, 6))
    mlp_3step_s = time.perf_counter() - t2

    final_weight_sha256 = _weights_sha256(net)
    weights_changed = final_weight_sha256 != init_weight_sha256
    if not weights_changed:
        raise SystemExit("FAIL: MLP weights did not change after 3 Adam steps")

    pkg_versions: dict[str, str | None] = {}
    for pkg in ("torch", "numpy", "scipy", "ray", "gymnasium", "vllm", "transformers"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    shm_total_bytes = None
    if os.path.isdir("/dev/shm"):
        shm_total_bytes = shutil.disk_usage("/dev/shm").total

    report = {
        "probe_kind": "generic_offline_torch_cpu_smoke_only",
        "os": platform.system(),
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "torch_num_threads": torch.get_num_threads(),
        "cpu_isa_flags": _cpu_isa_flags(),
        "dev_shm_total_bytes": shm_total_bytes,
        "import_s": round(import_s, 4),
        "matmul_128_s": round(matmul_128_s, 4),
        "matmul_checksum": round(matmul_checksum, 4),
        "mlp_3step_s": round(mlp_3step_s, 4),
        "losses": losses,
        "grad_norms": grad_norms,
        "all_finite": True,
        "init_weight_sha256": init_weight_sha256,
        "final_weight_sha256": final_weight_sha256,
        "weights_changed": weights_changed,
        "vm_hwm": _vm_hwm(),
        "baked_packages": pkg_versions,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
