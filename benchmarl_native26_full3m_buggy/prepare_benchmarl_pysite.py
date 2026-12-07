#!/usr/bin/env python3
"""Prepare pinned dependencies and unmodified upstream BenchMARL for the matched buggy arm.

Runs inside the verified Torch 2.6 / Py3.10 container BEFORE offline (`--network=none`) timing:
1. Downloads ONLY exact pinned PyPI wheels/sdists from `deps_manifest.json` and checks exact bytes + SHA-256.
2. Downloads BenchMARL@804aeff122 tarball (size-bounded), extracts via 3-pass safe tar extractor (zero `extractall`),
   verifies all 7 pinned BenchMARL primary files (incl. MIT LICENSE and unmodified masac.py).
3. Pins the whole archive to the fixed run's recorded SHA and leaves masac.py byte-identical to upstream.
4. Installs pinned deps into `$PYSITE` via `pip install --no-deps --no-index --no-build-isolation --target`, verifying
   baked `torch==2.6.0` path is untouched.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import posixpath
import shutil
import subprocess
import sys
import tarfile
import time
import tokenize
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

_OLD_HUNK_1 = '                {"action_value": Unbounded(shape=(n_actions,))}\n'
_NEW_HUNK_1 = '                {"action_value": Unbounded(shape=(n_actions * n_agents,))}\n'
_OLD_HUNK_2 = (
    "                lambda value: value.unsqueeze(-2).expand(\n"
    "                    *value.shape[:-1], n_agents, n_actions\n"
    "                ),\n"
)
_NEW_HUNK_2 = (
    "                lambda value: value.reshape(\n"
    "                    *value.shape[:-1], n_agents, n_actions\n"
    "                ),\n"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_bounded(url: str, dest: Path, max_bytes: int) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
    req = urllib.request.Request(url, headers={"User-Agent": "benchmarl-native26-prepare/1.0"})
    total = 0
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out_f:
            if getattr(resp, "status", 200) != 200:
                raise RuntimeError(f"HTTP {resp.status} downloading {url}")
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError(f"Download exceeded max_bytes={max_bytes}: {url}")
                h.update(chunk)
                out_f.write(chunk)
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return total, h.hexdigest()


def safe_extract_github_tarball(tar_path: Path, dest_dir: Path, expected_sha_prefix: str) -> dict[str, Any]:
    """3-pass safe tar extractor (zero extractall); allows only verified internal relative file symlinks."""
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        if not members:
            raise RuntimeError("Tarball is empty")

        top_prefixes: set[str] = set()
        regular_files: set[PurePosixPath] = set()
        dirs: set[PurePosixPath] = set()
        symlinks: dict[PurePosixPath, str] = {}
        seen: set[PurePosixPath] = set()
        entries: list[tuple[PurePosixPath, tarfile.TarInfo]] = []

        for m in members:
            name = m.name
            if not name or "\x00" in name or name.startswith("/") or "\\" in name:
                raise RuntimeError(f"Unsafe tar member path: {name!r}")
            parts = PurePosixPath(name).parts
            if not parts or any(p in ("..", ".", "") for p in parts):
                raise RuntimeError(f"Unsafe tar traversal path: {name!r}")
            if m.islnk() or m.isdev() or m.isfifo() or not (m.isfile() or m.isdir() or m.issym()):
                raise RuntimeError(f"Unsupported tar member type: {name!r} ({m.type!r})")
            top_prefixes.add(parts[0])
            if len(parts) <= 1:
                continue
            rel = PurePosixPath(*parts[1:])
            if rel in seen:
                raise RuntimeError(f"Duplicate tar path: {rel.as_posix()!r}")
            seen.add(rel)
            if m.isfile():
                regular_files.add(rel)
                dirs.update(a for a in rel.parents if a != PurePosixPath("."))
            elif m.isdir():
                dirs.add(rel)
                dirs.update(a for a in rel.parents if a != PurePosixPath("."))
            elif m.issym():
                symlinks[rel] = m.linkname
            entries.append((rel, m))

        if len(top_prefixes) != 1:
            raise RuntimeError(f"Expected 1 top dir in tarball, got {sorted(top_prefixes)}")
        top_prefix = next(iter(top_prefixes))
        if expected_sha_prefix not in top_prefix:
            raise RuntimeError(f"Tarball top dir {top_prefix!r} missing commit {expected_sha_prefix!r}")

        validated_syms: list[tuple[PurePosixPath, str, PurePosixPath]] = []
        all_paths = regular_files | dirs | set(symlinks.keys())
        for rel in sorted(symlinks):
            ln = symlinks[rel]
            if not ln or "\x00" in ln or ln.startswith("/") or "\\" in ln:
                raise RuntimeError(f"Unsafe symlink {rel.as_posix()!r} -> {ln!r}")
            if any(rel in other.parents for other in all_paths):
                raise RuntimeError(f"Symlink shadows directory: {rel.as_posix()!r}")
            base = "" if rel.parent == PurePosixPath(".") else rel.parent.as_posix()
            norm = posixpath.normpath(posixpath.join(base, ln))
            if norm in ("", ".", "..") or norm.startswith("../") or norm.startswith("/"):
                raise RuntimeError(f"Outside-root symlink {rel.as_posix()!r} -> {ln!r}")
            tgt = PurePosixPath(norm)
            if tgt == rel or tgt in symlinks or tgt not in regular_files:
                raise RuntimeError(f"Invalid/chained/non-file symlink {rel.as_posix()!r} -> {ln!r}")
            validated_syms.append((rel, ln, tgt))

        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = dest_dir.parent / f".{dest_dir.name}.staging.{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=False)
        staging_res = staging.resolve()
        n_files = 0
        try:
            for rel, m in entries:
                if m.issym():
                    continue
                target = (staging_res / Path(*rel.parts)).resolve()
                if not target.is_relative_to(staging_res) or target == staging_res:
                    raise RuntimeError(f"Member escapes staging: {m.name!r}")
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is None:
                        raise RuntimeError(f"Cannot extract {m.name!r}")
                    with src_f, target.open("wb") as out_f:
                        shutil.copyfileobj(src_f, out_f)
                    n_files += 1
            for rel, ln, tgt in validated_syms:
                lp = staging_res / Path(*rel.parts)
                lp.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(ln, lp)
                real = lp.resolve(strict=True)
                exp_real = (staging_res / Path(*tgt.parts)).resolve(strict=True)
                if real != exp_real or not real.is_relative_to(staging_res) or not real.is_file():
                    raise RuntimeError(f"Post-create symlink check failed: {rel.as_posix()!r}")
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            os.replace(staging, dest_dir)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return {"top_prefix": top_prefix, "extracted_files": n_files, "symlinks_count": len(validated_syms)}


def apply_minimal_coupled_masac_fix(orig_text: str) -> str:
    """Apply ONLY the 2 coupled lines in Masac.get_discrete_value_module (zero COMA/unrelated edits)."""
    if orig_text.count(_OLD_HUNK_1) != 1 or orig_text.count(_OLD_HUNK_2) != 1:
        raise RuntimeError(f"Unexpected anchor counts: h1={orig_text.count(_OLD_HUNK_1)}, h2={orig_text.count(_OLD_HUNK_2)}")
    return orig_text.replace(_OLD_HUNK_1, _NEW_HUNK_1, 1).replace(_OLD_HUNK_2, _NEW_HUNK_2, 1)


def revert_minimal_coupled_masac_fix(fixed_text: str) -> str:
    """Exact inverse restoring original BenchMARL@804aeff122 masac.py verbatim."""
    if fixed_text.count(_NEW_HUNK_1) != 1 or fixed_text.count(_NEW_HUNK_2) != 1:
        raise RuntimeError("Unexpected fixed anchor counts for reversal")
    return fixed_text.replace(_NEW_HUNK_1, _OLD_HUNK_1, 1).replace(_NEW_HUNK_2, _OLD_HUNK_2, 1)


def verify_minimal_coupled_masac_patch(orig_bytes: bytes, fixed_bytes: bytes, spec: dict[str, Any]) -> dict[str, Any]:
    """Verify exact before/after SHA-256, comment preservation, AST validity, and exact reversibility."""
    orig_sha = sha256_bytes(orig_bytes)
    fixed_sha = sha256_bytes(fixed_bytes)
    if orig_sha != spec["orig_sha256"] or len(orig_bytes) != int(spec["orig_bytes"]):
        raise RuntimeError(f"Orig masac.py mismatch: {orig_sha} ({len(orig_bytes)}B)")
    if fixed_sha != spec["fixed_sha256"] or len(fixed_bytes) != int(spec["fixed_bytes"]):
        raise RuntimeError(f"Fixed masac.py mismatch: {fixed_sha} ({len(fixed_bytes)}B)")

    orig_text = orig_bytes.decode("utf-8")
    fixed_text = fixed_bytes.decode("utf-8")
    if revert_minimal_coupled_masac_fix(fixed_text).encode("utf-8") != orig_bytes:
        raise RuntimeError("Patch reversal did not restore exact original masac.py")

    orig_comments = [t.string for t in tokenize.generate_tokens(io.StringIO(orig_text).readline) if t.type == tokenize.COMMENT]
    fixed_comments = [t.string for t in tokenize.generate_tokens(io.StringIO(fixed_text).readline) if t.type == tokenize.COMMENT]
    if orig_comments != fixed_comments:
        raise RuntimeError("Comments differ after minimal coupled patch")

    ast.parse(orig_text, filename="orig_masac.py")
    ast.parse(fixed_text, filename="fixed_masac.py")
    if "get_discrete_value_module_decoupled" in fixed_text or "coupled_discrete_values" in fixed_text:
        raise RuntimeError("COMA/decoupled code unexpectedly present in minimal coupled masac.py")

    return {
        "orig_sha256": orig_sha,
        "fixed_sha256": fixed_sha,
        "comment_tokens_preserved": len(orig_comments),
        "exact_reversibility_ok": True,
        "no_coma_or_unrelated_pr_changes": True,
    }


def verify_tarball_pin(bm: dict[str, Any], size: int | None = None, digest: str | None = None) -> None:
    expected = bm.get("tarball_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise RuntimeError("Missing/invalid pre-frozen BenchMARL tarball SHA256")
    if not isinstance(bm.get("tarball_bytes"), int) or bm["tarball_bytes"] <= 0:
        raise RuntimeError("Missing/invalid pre-frozen BenchMARL tarball size")
    if size is not None and (size != bm["tarball_bytes"] or digest != expected):
        raise RuntimeError("BenchMARL full tarball size/SHA256 differs from frozen fixed-arm receipt")


def verify_original_masac(path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Original masac.py must be a regular non-symlink file")
    data = path.read_bytes()
    if len(data) != spec["orig_bytes"] or sha256_bytes(data) != spec["orig_sha256"]:
        raise RuntimeError("masac.py is not the exact original upstream file")
    return {"orig_sha256": sha256_bytes(data), "orig_bytes": len(data),
            "unmodified_upstream": True, "minimal_coupled_fix_applied": False}


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare pinned pysite + unmodified upstream BenchMARL")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--report-out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    deps = json.loads(args.manifest.read_text(encoding="utf-8"))
    bm = deps["upstream_benchmarl"]
    img = deps["official_image"]
    verify_tarball_pin(bm)
    work_dir = args.work_dir.resolve()
    wheels_dir = work_dir / "wheels"
    pysite_dir = work_dir / "pysite"
    bm_tree = work_dir / "benchmarl_buggy_src"
    wheels_dir.mkdir(parents=True, exist_ok=True)
    pysite_dir.mkdir(parents=True, exist_ok=True)

    # Record baked torch path BEFORE touching pysite (must stay untouched!)
    import torch
    baked_torch_file = str(Path(torch.__file__).resolve())
    baked_torch_ver = str(torch.__version__)
    py_minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    if py_minor != img["expected_python_minor"]:
        raise RuntimeError(f"Expected Python {img['expected_python_minor']}, got {py_minor}")
    if not baked_torch_ver.startswith(img["expected_torch_prefix"]):
        raise RuntimeError(f"Expected baked torch {img['expected_torch_prefix']}*, got {baked_torch_ver}")

    # 1. Download & strictly verify every pinned PyPI artifact (exact size + SHA-256)
    downloaded_pkgs: list[dict[str, Any]] = []
    local_pkg_paths: list[Path] = []
    for item in deps["pinned_pypi_whitelist"]:
        dst = wheels_dir / item["filename"]
        exp_bytes = int(item["bytes"])
        exp_sha = str(item["sha256"])
        got_bytes, got_sha = _download_bounded(str(item["url"]), dst, max_bytes=exp_bytes + 1024)
        if got_bytes != exp_bytes or got_sha != exp_sha:
            raise RuntimeError(f"PyPI artifact mismatch for {item['filename']}: {got_bytes}/{got_sha} != {exp_bytes}/{exp_sha}")
        local_pkg_paths.append(dst)
        downloaded_pkgs.append({"name": item["name"], "version": item["version"], "filename": item["filename"], "bytes": got_bytes, "sha256": got_sha})

    # 2. Install pinned artifacts into isolated pysite WITHOUT touching baked torch or network
    pip_cmd = [
        sys.executable, "-m", "pip", "install",
        "--no-deps", "--no-index", "--no-build-isolation", "--no-compile",
        "--target", str(pysite_dir),
        *[str(p) for p in local_pkg_paths],
    ]
    proc = subprocess.run(pip_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"pip install --no-deps --no-index failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-1500:]}")

    # Refuse any shadowed torch installation inside pysite
    if (pysite_dir / "torch").exists():
        raise RuntimeError("Baked torch was unexpectedly shadowed inside pysite")

    # 3. Verify whole archive before extraction; leave original source unchanged.
    bm_tar = work_dir / "benchmarl_804aeff122.tar.gz"
    tar_bytes, tar_sha = _download_bounded(str(bm["tarball_url"]), bm_tar, max_bytes=int(bm["max_tarball_bytes"]))
    verify_tarball_pin(bm, tar_bytes, tar_sha)
    ext_info = safe_extract_github_tarball(bm_tar, bm_tree, str(bm["commit_sha"]))

    for rel, meta in bm["pinned_source_file_sha256"].items():
        fp = bm_tree / rel
        if not fp.is_file() or fp.is_symlink():
            raise RuntimeError(f"Pinned BenchMARL file missing/symlink: {rel}")
        got_sha = sha256_file(fp)
        if fp.stat().st_size != int(meta["bytes"]) or got_sha != str(meta["sha256"]):
            raise RuntimeError(f"BenchMARL file mismatch for {rel}: {fp.stat().st_size}/{got_sha} != {meta['bytes']}/{meta['sha256']}")

    lic_text = (bm_tree / "LICENSE").read_text(encoding="utf-8")
    if "MIT License" not in lic_text:
        raise RuntimeError("MIT License text missing in BenchMARL LICENSE")

    patch_spec = bm["minimal_coupled_2line_fix"]
    masac_p = bm_tree / patch_spec["target_relpath"]
    source_proof = verify_original_masac(masac_p, patch_spec)

    report = {
        "stage": "prepare_benchmarl_pysite",
        "status": "PASS_PREPARE_BUGGY",
        "baked_python": sys.version.split()[0],
        "baked_torch_version": baked_torch_ver,
        "baked_torch_file": baked_torch_file,
        "baked_torch_untouched": True,
        "pysite_dir": str(pysite_dir),
        "benchmarl_buggy_src": str(bm_tree),
        "benchmarl_tarball": {"bytes": tar_bytes, "sha256": tar_sha, "extract": ext_info},
        "upstream_masac_proof": source_proof,
        "installed_pypi_whitelist_count": len(downloaded_pkgs),
        "installed_pypi_whitelist": downloaded_pkgs,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "elapsed_sec": report["elapsed_sec"], "installed_count": len(downloaded_pkgs), "masac_orig_sha256": source_proof["orig_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
