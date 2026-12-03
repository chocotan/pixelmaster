#!/usr/bin/env bash
# Memory-safe incremental local build & test entrypoint for PixelMaster.
# Always caps Halide AOT generators inside systemd-run user cgroups (no swap)
# so generator IR/LLVM builds cannot exhaust host RAM.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"

export PM_HALIDE_ROOT="${PM_HALIDE_ROOT:-$repo_root/build/halide-sdk}"
dev_out="$PM_BUILD_ROOT/dev/halide-cuda-tone"
jobs="${PM_HALIDE_DEV_JOBS:-2}"
mode="dev"

usage() {
  cat <<'EOF'
Usage: scripts/dev-local-build.sh [--check-one | --dev | --release-cuda | --all-backends]
  --check-one     Configure dev CUDA CMake and benchmark pm_u5_render_preview under 4G cgroup cap.
  --dev           Run --check-one, full dev Halide CUDA + ctest (8G cap), pm-napi, and Electron checks/build.
  --release-cuda  Build release CUDA worker (6G cgroup cap), update build/backend-workers-v50, pm-napi, Electron.
  --all-backends  Rebuild independent CUDA/OpenCL/CPU release workers serially (jobs=2) + pm-napi + Electron.
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --check-one) mode="check-one"; shift ;;
    --dev) mode="dev"; shift ;;
    --release-cuda) mode="release-cuda"; shift ;;
    --all-backends) mode="all-backends"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; usage; exit 2 ;;
  esac
done

(( jobs >= 1 && jobs <= 2 )) || {
  printf 'PM_HALIDE_DEV_JOBS=%s clamped to 2 for host memory safety\n' "$jobs" >&2
  jobs=2
}

[[ -f "$PM_HALIDE_ROOT/lib/cmake/Halide/HalideConfig.cmake" ]] || {
  printf 'Missing HalideConfig.cmake under PM_HALIDE_ROOT=%s\n' "$PM_HALIDE_ROOT" >&2
  exit 2
}

require_systemd_user() {
  command -v systemd-run >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1 || {
    printf 'systemd user manager required for memory-capped builds\n' >&2
    exit 2
  }
}

run_capped() {
  local mem_max="$1"
  shift
  require_systemd_user
  local unit="pixelmaster-local-$$-${RANDOM}"
  systemd-run --user --wait --pipe --collect --unit="$unit" \
    -p MemoryAccounting=yes \
    -p MemoryHigh="$mem_max" \
    -p MemoryMax="$mem_max" \
    -p MemorySwapMax=0 \
    -p OOMPolicy=stop \
    -p RuntimeMaxSec=2400s \
    "$@"
}

check_one_preview() {
  local cmake_dir="$dev_out/cmake"
  mkdir -p "$cmake_dir"
  cmake -G Ninja -S "$repo_root/rust/pm-halide-worker/halide" -B "$cmake_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DHalide_DIR="$PM_HALIDE_ROOT/lib/cmake/Halide" \
    -DPM_HALIDE_BACKEND=cuda \
    -DPM_HALIDE_TARGET=host-cuda-cuda_capability_86
  printf '=== Benchmarking single Halide CUDA generator (pm_u5_render_preview, cap=4G) ===\n'
  rm -f "$cmake_dir/pm_u5_render_preview.o" "$cmake_dir/pm_u5_render_preview.device_code"
  run_capped 4G /usr/bin/cmake --build "$cmake_dir" --target pm_u5_render_preview -j 1
}

build_rust_napi_and_electron() {
  printf '=== Running pm-engine color contract tests & building release pm-napi ===\n'
  (
    cd "$repo_root/rust"
    cargo test -p pm-engine --test halide_color_contract
    cargo test -p pm-engine --test halide_detail_contract
    cargo test -p pm-engine --lib
    cargo build --release -p pm-napi
  )
  cp -f "$repo_root/rust/target/release/libpm_napi.so" "$repo_root/electron/native/pm_napi.node"
  printf '=== Typechecking, testing, and building Electron frontend ===\n'
  (
    cd "$repo_root/electron"
    npx tsc --noEmit
    npx vitest run
    npm run build
  )
}

update_release_cuda_worker() {
  local workers_dir="$PM_BUILD_ROOT/backend-workers-v50"
  local rel_target="$PM_BUILD_TMP/halide-cuda-release-target"
  mkdir -p "$workers_dir"
  printf '=== Building release CUDA pm-halide-worker (PM_HALIDE_BUILD_JOBS=%s) ===\n' "$jobs"
  unset PM_HALIDE_DEV_AOT_DIR
  PM_HALIDE_BUILD_JOBS="$jobs" \
  CARGO_TARGET_DIR="$rel_target" \
    cargo build --manifest-path "$repo_root/rust/Cargo.toml" \
      -p pm-halide-worker --no-default-features --features halide-aot \
      --release --bin pm-halide-worker
  local worker="$rel_target/release/pm-halide-worker"
  "$worker" probe >"$workers_dir/probe-cuda.json"
  jq -e '.kind == "probe" and .identity.backend == "cuda"' "$workers_dir/probe-cuda.json" >/dev/null
  install -m 755 "$worker" "$workers_dir/pm-halide-worker-cuda"
  printf 'Updated release CUDA worker: %s\n' "$workers_dir/pm-halide-worker-cuda"
}

run_dev_contract_tests() {
  local cmake_dir="$dev_out/cmake"
  printf '=== Building and running Halide CUDA contract tests (jobs=%s, cap=6G) ===\n' "$jobs"
  run_capped 6G /usr/bin/cmake --build "$cmake_dir" \
    --target pm_runtime_native_contract pm_u3_generator_contract pm_lightcraft_color_contract \
    -j "$jobs"
  ctest --test-dir "$cmake_dir" --output-on-failure \
    -R "^(pm_runtime_native_contract|pm_u3_generator_contract|pm_lightcraft_color_contract)$"
}

case "$mode" in
  check-one)
    check_one_preview
    ;;
  dev)
    check_one_preview
    run_dev_contract_tests
    printf '=== Building dev debug pm-halide-worker ===\n'
    run_capped 6G env PM_HALIDE_ROOT="$PM_HALIDE_ROOT" PM_HALIDE_DEV_JOBS="$jobs" PM_HALIDE_DEV_SKIP_TEST=1 \
      bash "$repo_root/scripts/build-halide-dev-worker.sh" --out "$dev_out"
    build_rust_napi_and_electron
    ;;
  release-cuda)
    check_one_preview
    run_dev_contract_tests
    update_release_cuda_worker
    build_rust_napi_and_electron
    ;;
  all-backends)
    check_one_preview
    PM_HALIDE_SERIAL_BACKENDS=1 \
    PM_HALIDE_BUILD_JOBS="$jobs" \
      bash "$repo_root/scripts/build-halide-backend-workers.sh" --out "$PM_BUILD_ROOT/backend-workers-v50"
    build_rust_napi_and_electron
    ;;
esac
