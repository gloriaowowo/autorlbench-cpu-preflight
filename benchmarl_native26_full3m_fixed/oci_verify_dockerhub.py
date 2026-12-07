#!/usr/bin/env python3
"""Pure-stdlib Docker Hub OCI provenance verifier for pinned Torch 2.6 image (pre-pull + post-pull)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ACCEPT_INDEX = "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json"
ACCEPT_MANIFEST = "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
ACCEPT_CONFIG = "application/vnd.oci.image.config.v1+json, application/vnd.docker.container.image.v1+json"


class _NoCrossHostAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header whenever redirecting across hosts (e.g. Docker Hub -> CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and (
            urllib.parse.urlparse(req.full_url).netloc.lower()
            != urllib.parse.urlparse(newurl).netloc.lower()
        ):
            for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                for hkey in list(hdr_map.keys()):
                    if hkey.lower() == "authorization":
                        hdr_map.pop(hkey, None)
        return new_req


def _get_anon_token(opener: urllib.request.OpenerDirector, www_auth: str) -> str:
    m_realm = re.search(r'realm="([^"]+)"', www_auth)
    if not m_realm:
        raise RuntimeError(f"Malformed www-authenticate challenge: {www_auth!r}")
    realm = m_realm.group(1)
    svc = re.search(r'service="([^"]+)"', www_auth)
    scope = re.search(r'scope="([^"]+)"', www_auth)
    params: list[str] = []
    if svc:
        params.append("service=" + urllib.parse.quote(svc.group(1), safe=""))
    if scope:
        params.append("scope=" + urllib.parse.quote(scope.group(1), safe=":"))
    url = realm + ("?" + "&".join(params) if params else "")
    with opener.open(urllib.request.Request(url, headers={"User-Agent": "benchmarl-timing-oci/1.0"}), timeout=25) as r:
        data = json.loads(r.read(262144).decode("utf-8"))
    tok = data.get("token") or data.get("access_token")
    if not tok:
        raise RuntimeError("Empty anonymous Docker Hub bearer token")
    return str(tok)


def _oci_get(opener: urllib.request.OpenerDirector, url: str, accept: str, tok: str | None = None):
    hdrs = {"Accept": accept, "User-Agent": "benchmarl-timing-oci/1.0"}
    if tok:
        hdrs["Authorization"] = "Bearer " + tok
    try:
        with opener.open(urllib.request.Request(url, headers=hdrs), timeout=30) as r:
            raw = r.read(4 * 1024 * 1024)
            lower_hdrs = {k.lower(): v for k, v in r.headers.items()}
            return raw, lower_hdrs, json.loads(raw.decode("utf-8")), tok
    except urllib.error.HTTPError as exc:
        e_hdrs = {k.lower(): v for k, v in exc.headers.items()}
        if exc.code == 401 and tok is None and "www-authenticate" in e_hdrs:
            tok = _get_anon_token(opener, e_hdrs["www-authenticate"])
            return _oci_get(opener, url, accept, tok=tok)
        raise


def verify_remote_chain(img: dict[str, Any]) -> dict[str, Any]:
    """Verify Docker Hub OCI index -> linux/amd64 child -> 80 layers -> config blob SHA-256."""
    t0 = time.monotonic()
    opener = urllib.request.build_opener(_NoCrossHostAuthRedirect())
    base = str(img["registry_api_base"]).rstrip("/")
    exp_idx = str(img["expected_index_digest"])
    exp_child = str(img["expected_amd64_child_digest"])
    exp_cfg = str(img["expected_config_digest"])
    exp_layers = int(img["expected_layer_count"])
    exp_bytes = int(img["expected_compressed_bytes"])

    idx_raw, ih, idx, tok = _oci_get(opener, f"{base}/manifests/{exp_idx}", ACCEPT_INDEX)
    actual_idx = "sha256:" + hashlib.sha256(idx_raw).hexdigest()
    hdr_idx = ih.get("docker-content-digest")
    if actual_idx != exp_idx or (hdr_idx and hdr_idx != exp_idx):
        raise RuntimeError(f"Index digest mismatch: actual={actual_idx!r}, header={hdr_idx!r}, expected={exp_idx!r}")

    amd64 = [
        m for m in idx.get("manifests", [])
        if (m.get("platform") or {}).get("os") == img["expected_os"]
        and (m.get("platform") or {}).get("architecture") == img["expected_arch"]
    ]
    if len(amd64) != 1 or amd64[0].get("digest") != exp_child:
        raise RuntimeError(f"amd64 child digest mismatch: {amd64!r} != {exp_child!r}")

    ch_raw, ch, child, tok = _oci_get(opener, f"{base}/manifests/{exp_child}", ACCEPT_MANIFEST, tok=tok)
    actual_ch = "sha256:" + hashlib.sha256(ch_raw).hexdigest()
    hdr_ch = ch.get("docker-content-digest")
    if actual_ch != exp_child or (hdr_ch and hdr_ch != exp_child):
        raise RuntimeError(f"Child digest mismatch: actual={actual_ch!r}, header={hdr_ch!r}, expected={exp_child!r}")

    cfg_dg = (child.get("config") or {}).get("digest")
    if cfg_dg != exp_cfg:
        raise RuntimeError(f"Config digest mismatch: {cfg_dg!r} != {exp_cfg!r}")

    layers = child.get("layers", [])
    comp_bytes = sum(int(layer.get("size", 0)) for layer in layers)
    if len(layers) != exp_layers or comp_bytes != exp_bytes:
        raise RuntimeError(f"Layer count/size mismatch: {len(layers)}/{comp_bytes} != {exp_layers}/{exp_bytes}")

    cfg_raw, _, cfg_json, _ = _oci_get(opener, f"{base}/blobs/{exp_cfg}", ACCEPT_CONFIG, tok=tok)
    actual_cfg = "sha256:" + hashlib.sha256(cfg_raw).hexdigest()
    if actual_cfg != exp_cfg:
        raise RuntimeError(f"Config blob sha256 mismatch: {actual_cfg!r} != {exp_cfg!r}")
    if cfg_json.get("os") != img["expected_os"] or cfg_json.get("architecture") != img["expected_arch"]:
        raise RuntimeError(f"Config os/arch mismatch: {cfg_json.get('os')}/{cfg_json.get('architecture')}")
    diff_ids = (cfg_json.get("rootfs") or {}).get("diff_ids") or []
    if len(diff_ids) != exp_layers:
        raise RuntimeError(f"Config rootfs diff_ids count mismatch: {len(diff_ids)} != {exp_layers}")

    return {
        "registry_api_base": base,
        "index_digest": exp_idx,
        "amd64_child_digest": exp_child,
        "config_digest": exp_cfg,
        "layer_count": len(layers),
        "compressed_bytes": comp_bytes,
        "compressed_gib": round(comp_bytes / (1024**3), 3),
        "os": cfg_json.get("os"),
        "architecture": cfg_json.get("architecture"),
        "diff_ids": diff_ids,
        "remote_verify_elapsed_s": round(time.monotonic() - t0, 3),
    }


def verify_pulled_image(img: dict[str, Any], expected_diff_ids: list[str], min_post_pull_gib: float) -> dict[str, Any]:
    """Verify local pulled Docker image ID, RepoDigests, RootFS diff_ids, and post-pull disk headroom."""
    ref = str(img["canonical_ref"])
    raw = subprocess.check_output(["docker", "image", "inspect", ref], text=True)
    items = json.loads(raw)
    if len(items) != 1:
        raise RuntimeError(f"Expected 1 inspected image, got {len(items)}")
    info = items[0]
    local_id = str(info.get("Id", ""))
    repo_digests = [str(x) for x in (info.get("RepoDigests") or [])]
    rootfs_layers = [str(x) for x in ((info.get("RootFS") or {}).get("Layers") or [])]
    unpacked_bytes = int(info.get("Size", 0))

    exp_cfg = str(img["expected_config_digest"])
    exp_idx = str(img["expected_index_digest"])
    exp_child = str(img["expected_amd64_child_digest"])
    if local_id not in {exp_cfg, exp_idx, exp_child}:
        raise RuntimeError(f"Local image ID mismatch: {local_id!r} not in {{{exp_cfg!r}, {exp_idx!r}, {exp_child!r}}}")
    suffix = str(img["expected_repo_digest_suffix"])
    if not any(rd == suffix or rd.endswith("/" + suffix) for rd in repo_digests):
        raise RuntimeError(f"RepoDigests {repo_digests!r} missing expected {suffix!r}")
    if info.get("Os") != img["expected_os"] or info.get("Architecture") != img["expected_arch"]:
        raise RuntimeError(f"Pulled os/arch mismatch: {info.get('Os')}/{info.get('Architecture')}")
    if rootfs_layers != expected_diff_ids:
        raise RuntimeError(f"Pulled RootFS layers mismatch ({len(rootfs_layers)} vs {len(expected_diff_ids)})")

    docker_root = subprocess.check_output(["docker", "info", "--format", "{{.DockerRootDir}}"], text=True).strip() or "/var/lib/docker"
    avail_bytes = int(subprocess.check_output(["sudo", "df", "-B1", "--output=avail", docker_root], text=True).strip().splitlines()[-1])
    avail_gib = round(avail_bytes / (1024**3), 3)
    if avail_gib < float(min_post_pull_gib):
        raise RuntimeError(f"Post-pull free disk {avail_gib} GiB < minimum {min_post_pull_gib} GiB")

    return {
        "local_image_id": local_id,
        "local_image_id_equals_config_digest": local_id == exp_cfg,
        "repo_digests": repo_digests,
        "os": info.get("Os"),
        "architecture": info.get("Architecture"),
        "rootfs_layer_count": len(rootfs_layers),
        "rootfs_diff_ids_exact_match": True,
        "unpacked_size_bytes": unpacked_bytes,
        "unpacked_size_gib": round(unpacked_bytes / (1024**3), 3),
        "docker_avail_after_pull_bytes": avail_bytes,
        "docker_avail_after_pull_gib": avail_gib,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Docker Hub OCI provenance for pinned Torch 2.6 image")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--mode", choices=["remote", "pulled"], required=True)
    ap.add_argument("--remote-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-post-pull-gib", type=float, default=15.0)
    args = ap.parse_args()

    deps = json.loads(args.manifest.read_text(encoding="utf-8"))
    img = deps["official_image"]
    if args.mode == "remote":
        res = verify_remote_chain(img)
    else:
        if not args.remote_json or not args.remote_json.is_file():
            raise SystemExit("--remote-json required for --mode pulled")
        rem = json.loads(args.remote_json.read_text(encoding="utf-8"))
        res = verify_pulled_image(img, rem["diff_ids"], args.min_post_pull_gib)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {k: v for k, v in res.items() if k != "diff_ids"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
