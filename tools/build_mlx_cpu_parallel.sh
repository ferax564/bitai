#!/usr/bin/env bash
# OPTIONAL CPU-only MLX profile. This is NOT the default install path.
# For Metal/GPU inference use: python3 -m pip install -r requirements-mlx.txt
# (stock mlx + mlx-metal; never force MLX_BUILD_METAL=OFF there).
set -euo pipefail

echo "NOTE: building optional CPU-only MLX (MLX_BUILD_METAL=OFF)." >&2
echo "For Metal inference, use requirements-mlx.txt instead of this script." >&2

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLX_TAG="v0.32.0"
MLX_SOURCE_DIR="${BITAI_MLX_SOURCE_DIR:-${PROJECT_DIR}/.codixing/mlx-0.32.0}"
MLX_VENV_DIR="${BITAI_MLX_VENV_DIR:-${PROJECT_DIR}/.venv}"
BUILD_JOBS="${BITAI_MLX_BUILD_JOBS:-6}"
PATCH_FILE="${PROJECT_DIR}/patches/mlx-0.32.0-cpu-affine-qmm-parallel.patch"

if [[ ! -d "${MLX_SOURCE_DIR}/.git" ]]; then
  mkdir -p "$(dirname "${MLX_SOURCE_DIR}")"
  git clone --depth 1 --branch "${MLX_TAG}" https://github.com/ml-explore/mlx.git "${MLX_SOURCE_DIR}"
fi

if git -C "${MLX_SOURCE_DIR}" apply --check "${PATCH_FILE}"; then
  git -C "${MLX_SOURCE_DIR}" apply "${PATCH_FILE}"
elif ! git -C "${MLX_SOURCE_DIR}" apply --reverse --check "${PATCH_FILE}"; then
  echo "MLX source exists but does not match ${MLX_TAG} or the BitAi patch" >&2
  exit 1
fi

if [[ ! -x "${MLX_VENV_DIR}/bin/python" ]]; then
  uv venv "${MLX_VENV_DIR}"
fi

uv pip install --python "${MLX_VENV_DIR}/bin/python" -r "${PROJECT_DIR}/requirements-mlx.txt"
CMAKE_ARGS="-DMLX_BUILD_METAL=OFF" \
  CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}" \
  uv pip install --python "${MLX_VENV_DIR}/bin/python" --reinstall --no-deps "${MLX_SOURCE_DIR}"

"${MLX_VENV_DIR}/bin/python" "${PROJECT_DIR}/tools/qwen_mlx_sparse_generate.py" \
  --device cpu --cpu-qmm-threads 8 --self-test
