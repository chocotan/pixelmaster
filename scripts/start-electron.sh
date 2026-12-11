#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
for retired_var in PM_RUNTIME_DIR PM_HALIDE_WORKER; do
  if [[ -v "$retired_var" ]]; then
    printf '%s is retired; unset it (wgpu rendering uses no runtime directory or worker)\n' "$retired_var" >&2
    exit 2
  fi
done
export PM_RETOUCH_MODELS="${PM_RETOUCH_MODELS:-$repo_dir/ml/exports}"
export PM_MODELS="${PM_MODELS:-$repo_dir/models}"
export ORT_DYLIB_PATH="${ORT_DYLIB_PATH:-$repo_dir/build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0}"
# CUDA and cuDNN must be visible before Electron starts; no runtime downloads.
for retouch_lib_dir in "$repo_dir/build/onnxruntime-gpu/lib" /opt/cuda/lib64 "$HOME"/venv/lib/python*/site-packages/nvidia/cudnn/lib; do
  if [[ -d "$retouch_lib_dir" ]]; then
    export LD_LIBRARY_PATH="$retouch_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
cd "$repo_dir"
exec "$repo_dir/electron/node_modules/electron/dist/electron" "$repo_dir/electron/dist-electron/main.js" "$@"
