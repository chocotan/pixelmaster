#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PM_STUDENT_MODELS="${PM_STUDENT_MODELS:-$repo_dir/ml/exports}"
export PM_RUNTIME_DIR="${PM_RUNTIME_DIR:-$repo_dir/build/backend-workers-v50}"
export PM_MODELS="${PM_MODELS:-$repo_dir/models}"
export ORT_DYLIB_PATH="${ORT_DYLIB_PATH:-$repo_dir/build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0}"
# CUDA and cuDNN must be visible before Electron starts; no runtime downloads.
for student_lib_dir in "$repo_dir/build/onnxruntime-gpu/lib" /opt/cuda/lib64 "$HOME"/venv/lib/python*/site-packages/nvidia/cudnn/lib; do
  if [[ -d "$student_lib_dir" ]]; then
    export LD_LIBRARY_PATH="$student_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
cd "$repo_dir"
exec "$repo_dir/electron/node_modules/electron/dist/electron" "$repo_dir/electron/dist-electron/main.js" "$@"
