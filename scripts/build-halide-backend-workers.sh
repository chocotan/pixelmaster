#!/usr/bin/env bash
# Build and attest independent CUDA, OpenCL, and CPU release workers.
set -euo pipefail
umask 077
unset PM_HALIDE_DEV_AOT_DIR

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
out_dir=''
cuda_authority=''
while (($#)); do
  case "$1" in
    --out) out_dir="${2:?missing --out value}"; shift 2 ;;
    --cuda-authority) cuda_authority="${2:?missing --cuda-authority value}"; shift 2 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
[[ -n "$out_dir" ]] || { printf '%s\n' '--out is required' >&2; exit 2; }
[[ -n "${PM_HALIDE_ROOT:-}" ]] || { printf 'PM_HALIDE_ROOT is required\n' >&2; exit 2; }
out_dir="$(pm_require_mutable_build_path PM_HALIDE_BACKEND_OUTPUT "$out_dir")"
pm_require_build_path PM_HALIDE_ROOT "$PM_HALIDE_ROOT" >/dev/null
if [[ -n "$cuda_authority" ]]; then
  cuda_authority="$(pm_require_build_path PM_HALIDE_AOT_BUILD_DIR "$cuda_authority")"
fi

rm -rf "$out_dir"
install -d -m 700 "$out_dir"
out_dir="$(realpath -e "$out_dir")"
build_root="$(mktemp -d "$PM_BUILD_TMP/halide-backend-build.XXXXXX")"
cleanup_build_root() { rm -rf "$build_root"; }
trap cleanup_build_root EXIT

# Build all three backends in parallel; each backend still pins
# PM_HALIDE_BUILD_JOBS for its qualified AOT generation.
build_one_worker() {
  local backend="$1" features="$2"
  local target_dir="$build_root/target-$backend"
  local log="$out_dir/build-$backend.log"
  local cargo_jobs="${PM_WORKER_CARGO_JOBS:-8}"
  CARGO_BUILD_JOBS="$cargo_jobs" PM_HALIDE_BUILD_JOBS="$pm_worker_jobs" \
    CARGO_TARGET_DIR="$target_dir" cargo build \
      --manifest-path "$repo_root/src-tauri/Cargo.toml" \
      -p pm-halide-worker --no-default-features --features "$features" \
      --release --bin pm-halide-worker >"$log" 2>&1 || {
        tail -100 "$log" >&2
        exit 3
      }
  chmod 600 "$log"
  local worker="$target_dir/release/pm-halide-worker"
  [[ -x "$worker" && ! -L "$worker" ]] || { printf 'missing %s worker\n' "$backend" >&2; exit 3; }
}
pm_worker_jobs="${PM_HALIDE_BUILD_JOBS:-4}"
if [[ "${PM_HALIDE_SERIAL_BACKENDS:-0}" == "1" ]]; then
  build_one_worker cuda halide-aot
  build_one_worker opencl halide-opencl
  build_one_worker cpu halide-cpu
else
  build_one_worker cuda halide-aot &
  cuda_pid=$!
  build_one_worker opencl halide-opencl &
  opencl_pid=$!
  build_one_worker cpu halide-cpu &
  cpu_pid=$!
  fail=0
  wait "$cuda_pid" || fail=1
  wait "$opencl_pid" || fail=1
  wait "$cpu_pid" || fail=1
  (( fail == 0 )) || exit 3
fi
for backend in cuda opencl cpu; do
  target_dir="$build_root/target-$backend"
  worker="$target_dir/release/pm-halide-worker"
  identity="$($worker aot-build-identity)"
  jq -e --arg backend "$backend" '.schema_version == 3 and .backend == $backend' <<<"$identity" >/dev/null
  aot_dir="$(jq -r '.aot_build_dir' <<<"$identity")"
  [[ -d "$aot_dir" && ! -L "$aot_dir" ]] || { printf 'missing %s AOT directory\n' "$backend" >&2; exit 3; }
  manifest="$aot_dir/aot-build-manifest.txt"
  archive="$aot_dir/cmake/libpm_halide_u1.a"
  [[ -f "$manifest" && -f "$archive" ]] || { printf 'incomplete %s AOT authority\n' "$backend" >&2; exit 3; }
  manifest_sha="$(sha256sum "$manifest" | awk '{print $1}')"
  archive_sha="$(sha256sum "$archive" | awk '{print $1}')"
  jq -e --arg manifest "$manifest_sha" --arg archive "$archive_sha" '
    .deterministic_manifest_sha256 == $manifest and
    .artifacts.linked_archive_sha256 == $archive
  ' <<<"$identity" >/dev/null
  grep -Fxq "backend=$backend" "$manifest"
  if [[ "$backend" == cuda && -n "$cuda_authority" ]]; then
    cmp -s "$manifest" "$cuda_authority/aot-build-manifest.txt" || {
      printf 'CUDA worker manifest differs from canonical authority\n' >&2
      exit 3
    }
    cmp -s "$archive" "$cuda_authority/cmake/libpm_halide_u1.a" || {
      printf 'CUDA worker archive differs from canonical authority\n' >&2
      exit 3
    }
  fi
  probe="$out_dir/probe-$backend.json"
  probe_error="$out_dir/probe-$backend.err"
  set +e
  python3 - "$worker" "$probe" "$probe_error" <<'PY'
import subprocess
import sys
worker, stdout_path, stderr_path = sys.argv[1:]
with open(stdout_path, "wb") as stdout, open(stderr_path, "wb") as stderr:
    try:
        completed = subprocess.run(
            [worker, "probe"], stdout=stdout, stderr=stderr, timeout=10, check=False
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(124)
if completed.returncode < 0:
    with open(stderr_path, "ab") as stderr:
        stderr.write(f"probe_signal={-completed.returncode}\n".encode())
    raise SystemExit(128 + -completed.returncode)
raise SystemExit(completed.returncode)
PY
  probe_status=$?
  set -e
  if [[ "$probe_status" == 124 ]]; then
    printf '%s backend execution probe timed out\n' "$backend" >&2
    exit 4
  fi
  if [[ "$probe_status" == 0 ]]; then
    jq -e --arg backend "$backend" '.kind == "probe" and .identity.backend == $backend' "$probe" >/dev/null
    runtime_available=true
  elif [[ "$backend" == opencl ]]; then
    runtime_available=false
    : >"$probe"
  else
    cat "$probe_error" >&2
    printf '%s backend execution probe failed\n' "$backend" >&2
    exit 4
  fi
  printf 'runtime_available=%s\n' "$runtime_available" >"$out_dir/runtime-$backend.txt"
  ldd "$worker" >"$out_dir/ldd-$backend.txt"
  if grep -Eiq 'libHalide|LLVM|wgpu|pollster|vulkan' "$out_dir/ldd-$backend.txt"; then
    printf '%s worker dynamically links a forbidden library\n' "$backend" >&2
    exit 4
  fi
  install -m 755 "$worker" "$out_dir/pm-halide-worker-$backend"
  install -d -m 700 "$out_dir/aot-$backend/cmake"
  install -m 600 "$manifest" "$out_dir/aot-$backend/aot-build-manifest.txt"
  install -m 600 "$archive" "$out_dir/aot-$backend/cmake/libpm_halide_u1.a"
  install -m 600 "$aot_dir/Halide-LICENSE.txt" "$out_dir/aot-$backend/Halide-LICENSE.txt"
  printf '%s\n' "$out_dir/aot-$backend" >"$out_dir/aot-$backend/path.txt"
  printf '%s\n' "$(sha256sum "$worker" | awk '{print $1}')" >"$out_dir/worker-$backend.sha256"
  chmod 600 "$probe" "$probe_error" "$out_dir/runtime-$backend.txt" \
    "$out_dir/ldd-$backend.txt" "$out_dir/aot-$backend/path.txt" \
    "$out_dir/worker-$backend.sha256"
done
cmp -s "$out_dir/aot-cuda/Halide-LICENSE.txt" "$out_dir/aot-opencl/Halide-LICENSE.txt"
cmp -s "$out_dir/aot-cuda/Halide-LICENSE.txt" "$out_dir/aot-cpu/Halide-LICENSE.txt"
printf 'HALIDE_BACKEND_WORKERS_PASS\n' >"$out_dir/summary.txt"
for backend in cuda opencl cpu; do
  printf '%s_worker_sha256=%s\n' "$backend" "$(cat "$out_dir/worker-$backend.sha256")" >>"$out_dir/summary.txt"
  printf '%s_manifest_sha256=%s\n' "$backend" \
    "$(sha256sum "$out_dir/aot-$backend/aot-build-manifest.txt" | awk '{print $1}')" \
    >>"$out_dir/summary.txt"
  printf '%s_runtime_available=%s\n' "$backend" "$(cut -d= -f2 "$out_dir/runtime-$backend.txt")" >>"$out_dir/summary.txt"
done
chmod 600 "$out_dir/summary.txt"
cleanup_build_root
trap - EXIT
cat "$out_dir/summary.txt"
