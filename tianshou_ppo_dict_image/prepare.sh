#!/usr/bin/env bash
# Networked prepare stage: installs the pure-Python/wheel dependencies the shared image lacks
# into $AUTORLBENCH_PREPARED/site. torch and numpy stay the image's own builds.
set -euo pipefail
PREPARED="${AUTORLBENCH_PREPARED:-/prepared}"
mkdir -p "$PREPARED/site"
python3 -V
python3 -m pip --version
python3 -m pip freeze > "$PREPARED/image_pip_freeze.txt"
grep -i -E '^(torch|numpy)==' "$PREPARED/image_pip_freeze.txt" > "$PREPARED/constraints.txt" || true
cat "$PREPARED/constraints.txt"
python3 -m pip install --no-cache-dir --target "$PREPARED/site" -c "$PREPARED/constraints.txt" \
  "gymnasium==1.2.3" "gymnasium-robotics==1.4.2" "mujoco==3.3.7" \
  "deepdiff>=7.0.1,<8" "h5py" "numba>=0.60.0" "overrides>=7.4,<8" "packaging" \
  "pandas>=2,<3" "pettingzoo>=1.22,<2" "sensai-utils>=1.6.0" "tensorboard" "tqdm" "matplotlib"
python3 -m pip freeze --path "$PREPARED/site" > "$PREPARED/site_pip_freeze.txt"
cat "$PREPARED/site_pip_freeze.txt"
