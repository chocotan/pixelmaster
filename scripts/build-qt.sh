#!/usr/bin/env bash
# Incremental developer build for the native Qt UI.
# The Halide worker is reused from the latest qualified/dev output; this script
# does not regenerate CPU/OpenCL/CUDA AOT unless the worker is missing.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_root="${PM_BUILD_ROOT:-$repo_root/build}"
qt_build="${PM_QT_BUILD_DIR:-$build_root/qt-build}"
engine_jobs="${CARGO_BUILD_JOBS:-$(nproc)}"
qt_jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-${PM_QT_BUILD_JOBS:-$(nproc)}}"
qt_generator="${CMAKE_GENERATOR:-Ninja}"

mkdir -p "$build_root/validation" "$qt_build"
export PM_BUILD_ROOT="$build_root"
export PM_BUILD_TMP="${PM_BUILD_TMP:-$build_root/tmp}"
mkdir -p "$PM_BUILD_TMP"

printf '%s\n' '== native Rust libraries (incremental) =='
CARGO_BUILD_JOBS="$engine_jobs" cargo build \
  --manifest-path "$repo_root/src-tauri/Cargo.toml" -p pm-ai --release
CARGO_BUILD_JOBS="$engine_jobs" cargo build \
  --manifest-path "$repo_root/src-tauri/Cargo.toml" -p pm-engine \
  --features native-capi --release

# Prefer the current revision's sealed worker. A developer can override this
# with PM_QT_WORKER_DIR without touching the source tree.
worker_dir="${PM_QT_WORKER_DIR:-$build_root/workers/rev17}"
# Require at least one backend worker. CUDA is preferred when present, but AMD
# OpenCL/CPU machines must still be able to launch the Qt app.
if [[ ! -x "$worker_dir/pm-halide-worker-cuda" && ! -x "$worker_dir/pm-halide-worker-opencl" && ! -x "$worker_dir/pm-halide-worker-cpu" ]]; then
  printf '%s\n' "missing Halide workers in: $worker_dir" >&2
  printf '%s\n' 'Build a worker once with scripts/build-halide-backend-workers.sh, then rerun.' >&2
  exit 2
fi

if [[ -f "$qt_build/CMakeCache.txt" ]]; then
  actual_generator="$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' "$qt_build/CMakeCache.txt")"
else
  actual_generator="$qt_generator"
fi
printf 'Qt build jobs: %s (generator: %s)\n' "$qt_jobs" "$actual_generator"

printf '%s\n' '== Qt configure (cached) =='
if [[ ! -f "$qt_build/CMakeCache.txt" ]]; then
  cmake -S "$repo_root/qt" -B "$qt_build" -G "$qt_generator" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPM_ENGINE_DIR="$repo_root/src-tauri/target/release"
else
  cmake -S "$repo_root/qt" -B "$qt_build" -DCMAKE_BUILD_TYPE=Release \
    -DPM_ENGINE_DIR="$repo_root/src-tauri/target/release"
fi
printf '%s\n' '== Qt build (incremental, parallel) =='
CMAKE_BUILD_PARALLEL_LEVEL="$qt_jobs" \
  cmake --build "$qt_build" --parallel "$qt_jobs"

for backend in cuda opencl cpu; do
  if [[ -x "$worker_dir/pm-halide-worker-$backend" ]]; then
    install -m 755 "$worker_dir/pm-halide-worker-$backend" \
      "$qt_build/pm-halide-worker-$backend"
  fi
done

# Bundled onnxruntime (CUDA 13 GPU build + CPU fallback), resolved by pm-ai
# via <exe>/onnxruntime-gpu/lib at runtime. Fetch once from
# https://github.com/microsoft/onnxruntime/releases (gpu_cuda13).
if [[ -d "$build_root/onnxruntime-gpu/lib" ]]; then
  rm -rf "$qt_build/onnxruntime-gpu"
  cp -a "$build_root/onnxruntime-gpu" "$qt_build/onnxruntime-gpu"
fi

printf 'Qt app: %s/pixelmaster-qt\n' "$qt_build"
