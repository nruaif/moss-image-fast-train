#!/usr/bin/env bash
# Build the AMD MI300X / MI325X (GFX942) tuned hipBLASLt COL16_4R16 FP8 GEMM library.
# Optional on NVIDIA CUDA (train_moss_image.py falls back to torch._scaled_mm automatically).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC="${REPO_ROOT}/src/moss_train/csrc/hblt_swiz_fp8.cpp"
OUT="${REPO_ROOT}/src/moss_train/libhblt_swiz_fp8.so"

echo "[build] Compiling ${SRC} -> ${OUT}..."
hipcc -O3 -std=c++17 -shared -fPIC "${SRC}" -lhipblaslt -o "${OUT}"
ls -lh "${OUT}"
echo "[build] Done! libhblt_swiz_fp8.so will be auto-loaded when --swiz_fp8 is enabled."
