#!/usr/bin/env bash
# U8 Halide-only release packaging / fault / NVIDIA-tuple gate.
# Private corpus paths never enter evidence; only SHA-256 digests are recorded.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
unset PM_HALIDE_DEV_AOT_DIR

source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
BUILD_ROOT="$PM_BUILD_ROOT"
TMP_ROOT="$PM_BUILD_TMP"

HALIDE_ROOT="${PM_HALIDE_ROOT:?PM_HALIDE_ROOT is required}"
AOT_BUILD_DIR="${PM_HALIDE_AOT_BUILD_DIR:?PM_HALIDE_AOT_BUILD_DIR is required}"
EVIDENCE_DIR="${PM_HALIDE_U8_EVIDENCE_DIR:-$BUILD_ROOT/evidence/release}"
SOURCE_ROOT="${PM_HALIDE_SOURCE_ROOT:-}"

HALIDE_ROOT="$(pm_require_build_path PM_HALIDE_ROOT "$HALIDE_ROOT")"
AOT_BUILD_DIR="$(pm_require_build_path PM_HALIDE_AOT_BUILD_DIR "$AOT_BUILD_DIR")"
EVIDENCE_DIR="$(pm_require_mutable_build_path PM_HALIDE_U8_EVIDENCE_DIR "$EVIDENCE_DIR")"

if [[ ! -d "$HALIDE_ROOT" || -L "$HALIDE_ROOT" ]]; then
  printf 'PM_HALIDE_ROOT must be a real directory: %s\n' "$HALIDE_ROOT" >&2
  exit 1
fi
if [[ ! -d "$AOT_BUILD_DIR" || -L "$AOT_BUILD_DIR" ]]; then
  printf 'PM_HALIDE_AOT_BUILD_DIR must be a real directory: %s\n' "$AOT_BUILD_DIR" >&2
  exit 1
fi
if [[ ! -f "$AOT_BUILD_DIR/aot-build-manifest.txt" || ! -f "$AOT_BUILD_DIR/cmake/libpm_halide_u1.a" ]]; then
  printf 'AOT directory missing deterministic manifest or linked archive\n' >&2
  exit 1
fi

HALIDE_ROOT="$(realpath -e "$HALIDE_ROOT")"
AOT_BUILD_DIR="$(realpath -e "$AOT_BUILD_DIR")"
if [[ -L "$EVIDENCE_DIR" ]]; then
  printf 'refusing symlinked evidence directory: %s\n' "$EVIDENCE_DIR" >&2
  exit 1
fi
install -d -m 700 "$EVIDENCE_DIR"
rm -f \
  "$EVIDENCE_DIR/gate-summary.txt" \
  "$EVIDENCE_DIR/worker.sha256" \
  "$EVIDENCE_DIR/tonecheck.sha256" \
  "$EVIDENCE_DIR/app.sha256" \
  "$EVIDENCE_DIR/bundle.sha256" \
  "$EVIDENCE_DIR/pixelmaster.deb" \
  "$EVIDENCE_DIR/bundle-contents.txt" \
  "$EVIDENCE_DIR/bundle-launch.log" \
  "$EVIDENCE_DIR/bundle-launch-attestation.txt" \
  "$EVIDENCE_DIR/bundle-stage.txt"

log() { printf '%s\n' "$*" | tee -a "$EVIDENCE_DIR/gate.log" >/dev/null; printf '%s\n' "$*"; }

fail() {
  printf 'FAIL: %s\n' "$*" | tee -a "$EVIDENCE_DIR/gate.log" >&2
  exit 1
}

: >"$EVIDENCE_DIR/gate.log"
chmod 600 "$EVIDENCE_DIR/gate.log"
log "[u8] evidence=$EVIDENCE_DIR"
log "[u8] halide_root=$HALIDE_ROOT"
log "[u8] aot_build_dir=$AOT_BUILD_DIR"

# --- NVIDIA tuple attestation ---
if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "nvidia-smi missing; U8 requires the allowlisted NVIDIA tuple"
fi
gpu_csv="$(nvidia-smi -i 0 --query-gpu=index,name,uuid,driver_version,compute_cap --format=csv,noheader | awk 'NR == 1 { sub(/\r$/, ""); print }')"
gpu_index="$(printf '%s' "$gpu_csv" | cut -d',' -f1 | sed 's/^ *//;s/ *$//')"
gpu_name="$(printf '%s' "$gpu_csv" | cut -d',' -f2 | sed 's/^ *//;s/ *$//')"
gpu_uuid="$(printf '%s' "$gpu_csv" | cut -d',' -f3 | sed 's/^ *//;s/ *$//')"
gpu_driver="$(printf '%s' "$gpu_csv" | cut -d',' -f4 | sed 's/^ *//;s/ *$//')"
gpu_cc="$(printf '%s' "$gpu_csv" | cut -d',' -f5 | sed 's/^ *//;s/ *$//')"
{
  printf 'gpu_index=%s\n' "$gpu_index"
  printf 'gpu_name=%s\n' "$gpu_name"
  printf 'gpu_uuid=%s\n' "$gpu_uuid"
  printf 'driver_version=%s\n' "$gpu_driver"
  printf 'compute_capability=%s\n' "$gpu_cc"
  printf 'fixed_halide_target=host-cuda-cuda_capability_86\n'
  printf 'ptx=sm_86\n'
} >"$EVIDENCE_DIR/nvidia-tuple.txt"
chmod 600 "$EVIDENCE_DIR/nvidia-tuple.txt"
log "[u8] nvidia tuple: index=$gpu_index $gpu_name uuid=$gpu_uuid driver=$gpu_driver cc=$gpu_cc"
# CUDA 25MP/50ms qualification is bound to nvidia-smi ordinal zero.
[[ "$gpu_index" == "0" ]] || fail "nvidia-smi did not return CUDA ordinal zero"
[[ "$gpu_name" == "NVIDIA GeForce RTX 5090" ]] \
  || fail "GPU '$gpu_name' differs from the CUDA SLA reference GPU"
[[ "$gpu_driver" == "610.57.04" ]] \
  || fail "driver '$gpu_driver' differs from the CUDA SLA reference driver"
[[ "$gpu_cc" == "12.0" ]] \
  || fail "compute capability '$gpu_cc' differs from the CUDA SLA reference device"

# Ambient device-selection overrides must not split the recorded tuple from the
# device exercised by the worker.
unset CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES HL_OCL_PLATFORM_NAME HL_OCL_DEVICE_TYPE
export HL_GPU_DEVICE=0

for command in cargo pnpm rustc jq dpkg-deb Xvfb xdpyinfo xwininfo setsid readelf sha256sum timeout nm ldd; do
  command -v "$command" >/dev/null || fail "missing release bundle dependency: $command"
done

# --- release worker + installable app bundle ---
export PM_HALIDE_ROOT="$HALIDE_ROOT"
export PM_HALIDE_AOT_BUILD_DIR="$AOT_BUILD_DIR"
if [[ -n "$SOURCE_ROOT" ]]; then
  export PM_HALIDE_SOURCE_ROOT="$SOURCE_ROOT"
fi

log "[u8] build independent CUDA/OpenCL/CPU release workers"
backend_workers="$EVIDENCE_DIR/backend-workers"
if ! scripts/build-halide-backend-workers.sh \
  --out "$backend_workers" --cuda-authority "$AOT_BUILD_DIR" \
  >"$EVIDENCE_DIR/worker-build.log" 2>&1 \
  || ! cargo build --manifest-path src-tauri/Cargo.toml \
    -p pm-engine --release --bin tonecheck \
    >>"$EVIDENCE_DIR/worker-build.log" 2>&1; then
  tail -100 "$EVIDENCE_DIR/worker-build.log" >&2
  fail "release backend worker build failed"
fi
chmod 600 "$EVIDENCE_DIR/worker-build.log"
cuda_probe="$backend_workers/probe-cuda.json"
expected_cuda_uuid="$(printf '%s' "$gpu_uuid" | sed 's/^GPU-//;s/-//g' | tr '[:upper:]' '[:lower:]')"
jq -e \
  --arg name "$gpu_name" \
  --arg uuid "$expected_cuda_uuid" \
  --arg driver "$gpu_driver" \
  --argjson major "${gpu_cc%%.*}" \
  --argjson minor "${gpu_cc#*.}" '
    .kind == "probe" and
    .identity.backend == "cuda" and
    .identity.device_index == 0 and
    .identity.name == $name and
    .identity.uuid == $uuid and
    .identity.compute_capability_major == $major and
    .identity.compute_capability_minor == $minor and
    .identity.nvidia_kernel_driver == $driver and
    .identity.device_vendor == "NVIDIA" and
    .identity.device_type == "gpu"
  ' "$cuda_probe" >/dev/null \
  || fail "CUDA worker probe identity differs from nvidia-smi ordinal zero"

worker="$backend_workers/pm-halide-worker-cuda"
opencl_worker="$backend_workers/pm-halide-worker-opencl"
cpu_worker="$backend_workers/pm-halide-worker-cpu"
tonecheck="$repo_root/src-tauri/target/release/tonecheck"
for binary in "$worker" "$opencl_worker" "$cpu_worker" "$tonecheck"; do
  [[ -x "$binary" ]] || fail "release binary missing: $binary"
done
worker_sha="$(sha256sum "$worker" | awk '{print $1}')"
opencl_worker_sha="$(sha256sum "$opencl_worker" | awk '{print $1}')"
cpu_worker_sha="$(sha256sum "$cpu_worker" | awk '{print $1}')"
tonecheck_sha="$(sha256sum "$tonecheck" | awk '{print $1}')"
printf '%s\n' "$worker_sha" >"$EVIDENCE_DIR/worker.sha256"
printf '%s\n' "$opencl_worker_sha" >"$EVIDENCE_DIR/worker-opencl.sha256"
printf '%s\n' "$cpu_worker_sha" >"$EVIDENCE_DIR/worker-cpu.sha256"
printf '%s\n' "$tonecheck_sha" >"$EVIDENCE_DIR/tonecheck.sha256"
chmod 600 "$EVIDENCE_DIR/worker.sha256" "$EVIDENCE_DIR/worker-opencl.sha256" \
  "$EVIDENCE_DIR/worker-cpu.sha256" "$EVIDENCE_DIR/tonecheck.sha256"
log "[u8] CUDA worker sha256=$worker_sha"
log "[u8] OpenCL worker sha256=$opencl_worker_sha"
log "[u8] CPU worker sha256=$cpu_worker_sha"
log "[u8] tonecheck sha256=$tonecheck_sha"

log "[u8] inspect release worker dependencies/symbols"
for backend_worker in "$worker" "$opencl_worker" "$cpu_worker"; do
  if ldd "$backend_worker" | grep -E 'libHalide|LLVM|wgpu|pollster|vulkan' >/dev/null; then
    ldd "$backend_worker" >&2
    fail "release backend worker dynamically links a forbidden library"
  fi
  if nm -an "$backend_worker" | grep -E 'LLVMInitialize|halide_compile|wgpu|pollster' >/dev/null; then
    fail "release backend worker contains forbidden compiler/JIT/wgpu symbols"
  fi
done
ldd "$worker" >"$EVIDENCE_DIR/worker-ldd.txt"
ldd "$opencl_worker" >"$EVIDENCE_DIR/worker-opencl-ldd.txt"
ldd "$cpu_worker" >"$EVIDENCE_DIR/worker-cpu-ldd.txt"
chmod 600 "$EVIDENCE_DIR"/worker*-ldd.txt
nm -an "$worker" | grep 'halide_cuda_run' >/dev/null \
  || fail "CUDA release worker missing halide_cuda_run"
nm -an "$opencl_worker" | grep 'halide_opencl_run' >/dev/null \
  || fail "OpenCL release worker missing halide_opencl_run"
if nm -an "$cpu_worker" | grep -E 'halide_(cuda|opencl)_run' >/dev/null; then
  fail "CPU worker unexpectedly contains a GPU runtime"
fi

log "[u8] stage exact backend workers/AOT resources for Tauri"
: >"$EVIDENCE_DIR/bundle-stage.txt"
stage_rollback="$(mktemp -d "$TMP_ROOT/halide-stage-rollback.XXXXXX")"
stage_binary_dir="$repo_root/src-tauri/binaries"
stage_resource_root="$repo_root/src-tauri/bundle/halide"
[[ -d "$stage_binary_dir" ]] && cp -a "$stage_binary_dir" "$stage_rollback/binaries"
[[ -d "$stage_resource_root" ]] && cp -a "$stage_resource_root" "$stage_rollback/halide"
stage_committed=false
cleanup_backend_stage() {
  if [[ "$stage_committed" != true ]]; then
    rm -rf "$stage_binary_dir" "$stage_resource_root"
    [[ -d "$stage_rollback/binaries" ]] && cp -a "$stage_rollback/binaries" "$stage_binary_dir"
    [[ -d "$stage_rollback/halide" ]] && {
      install -d -m 700 "$(dirname "$stage_resource_root")"
      cp -a "$stage_rollback/halide" "$stage_resource_root"
    }
  fi
  rm -rf "$stage_rollback"
}
trap cleanup_backend_stage EXIT
for backend in cuda opencl cpu; do
  backend_worker="$backend_workers/pm-halide-worker-$backend"
  backend_aot="$(cat "$backend_workers/aot-$backend/path.txt")"
  scripts/stage-halide-bundle.sh "$backend" "$backend_worker" "$backend_aot" \
    >>"$EVIDENCE_DIR/bundle-stage.txt" 2>&1 \
    || fail "Halide $backend bundle staging failed"
done
chmod 600 "$EVIDENCE_DIR/bundle-stage.txt"
grep -Fxq "worker_sha256=$worker_sha" "$EVIDENCE_DIR/bundle-stage.txt" \
  || fail "staged CUDA worker identity differs from release worker"
grep -Fxq "worker_sha256=$opencl_worker_sha" "$EVIDENCE_DIR/bundle-stage.txt" \
  || fail "staged OpenCL worker identity differs from release worker"
grep -Fxq "worker_sha256=$cpu_worker_sha" "$EVIDENCE_DIR/bundle-stage.txt" \
  || fail "staged CPU worker identity differs from release worker"

log "[u8] native Qt6 application Debian bundle build"
rm -rf build/qt-build
if ! PM_QT_WORKER_DIR="$backend_workers" PM_QT_BUILD_JOBS="${PM_QT_BUILD_JOBS:-$(nproc)}" \
  scripts/build-qt-package.sh >"$EVIDENCE_DIR/app-build.log" 2>&1; then
  tail -120 "$EVIDENCE_DIR/app-build.log" >&2
  fail "native Qt6 Debian bundle build failed"
fi
chmod 600 "$EVIDENCE_DIR/app-build.log"
app_bin="$repo_root/build/qt-build/pixelmaster-qt"
[[ -x "$app_bin" ]] || fail "native Qt app missing after successful build: $app_bin"
app_sha="$(sha256sum "$app_bin" | awk '{print $1}')"
printf '%s\n' "$app_sha" >"$EVIDENCE_DIR/app.sha256"
chmod 600 "$EVIDENCE_DIR/app.sha256"
log "[u8] app sha256=$app_sha"

shopt -s nullglob
deb_candidates=(build/qt-build/pixelmaster_*.deb)
((${#deb_candidates[@]} == 1)) || fail "expected exactly one fresh Debian bundle"
deb="${deb_candidates[0]}"
deb_sha="$(sha256sum "$deb" | awk '{print $1}')"
install -m 600 "$deb" "$EVIDENCE_DIR/pixelmaster.deb"
printf '%s\n' "$deb_sha" >"$EVIDENCE_DIR/bundle.sha256"
chmod 600 "$EVIDENCE_DIR/bundle.sha256"
log "[u8] Debian bundle sha256=$deb_sha"

bundle_root="$(mktemp -d "$TMP_ROOT/u8-bundle-root.XXXXXX")"
bundle_log="$EVIDENCE_DIR/bundle-contents.txt"
active_launch_root=''
active_launch_home=''
active_launch_runtime=''
active_xvfb_pid=''
active_app_pid=''
cleanup_release_runtime() {
  if [[ -n "$active_app_pid" ]]; then kill -TERM -- "-$active_app_pid" 2>/dev/null || true; fi
  if [[ -n "$active_xvfb_pid" ]]; then kill -TERM "$active_xvfb_pid" 2>/dev/null || true; fi
  if [[ -n "$active_app_pid" ]]; then wait "$active_app_pid" 2>/dev/null || true; fi
  if [[ -n "$active_xvfb_pid" ]]; then wait "$active_xvfb_pid" 2>/dev/null || true; fi
  rm -rf "$active_launch_root" "$active_launch_home" "$active_launch_runtime" "$bundle_root"
}
cleanup_release_exit() {
  cleanup_release_runtime
  cleanup_backend_stage
}
trap cleanup_release_exit EXIT
dpkg-deb --contents "$deb" >"$bundle_log"
dpkg-deb --extract "$deb" "$bundle_root"
chmod 600 "$bundle_log"
bundled_app="$bundle_root/usr/bin/pixelmaster-qt"
bundled_engine="$bundle_root/usr/lib/libpm_engine.so"
bundled_ai="$bundle_root/usr/lib/libpm_ai.so"
bundled_cuda_worker="$bundle_root/usr/bin/pm-halide-worker-cuda"
bundled_opencl_worker="$bundle_root/usr/bin/pm-halide-worker-opencl"
bundled_cpu_worker="$bundle_root/usr/bin/pm-halide-worker-cpu"
bundled_cuda_manifest="$bundle_root/usr/lib/PixelMaster/halide/cuda/aot-build-manifest.txt"
bundled_opencl_manifest="$bundle_root/usr/lib/PixelMaster/halide/opencl/aot-build-manifest.txt"
bundled_cpu_manifest="$bundle_root/usr/lib/PixelMaster/halide/cpu/aot-build-manifest.txt"
bundled_license="$bundle_root/usr/lib/PixelMaster/halide/Halide-LICENSE.txt"
bundled_desktop="$bundle_root/usr/share/applications/pixelmaster.desktop"
for file in "$bundled_app" "$bundled_engine" "$bundled_ai" "$bundled_cuda_worker" "$bundled_opencl_worker" \
  "$bundled_cpu_worker" "$bundled_cuda_manifest" "$bundled_opencl_manifest" \
  "$bundled_cpu_manifest" "$bundled_license" "$bundled_desktop"; do
  [[ -f "$file" && ! -L "$file" ]] || fail "Debian bundle is missing ${file#"$bundle_root"}"
done
expected_bundle_entries="$EVIDENCE_DIR/expected-bundle-entries.txt"
printf '%s\n' \
  'd usr' \
  'd usr/bin' \
  'd usr/lib' \
  'd usr/lib/PixelMaster' \
  'd usr/lib/PixelMaster/halide' \
  'd usr/lib/PixelMaster/halide/cpu' \
  'd usr/lib/PixelMaster/halide/cuda' \
  'd usr/lib/PixelMaster/halide/opencl' \
  'd usr/share' \
  'd usr/share/applications' \
  'f usr/bin/pixelmaster-qt' \
  'f usr/bin/pm-halide-worker-cpu' \
  'f usr/bin/pm-halide-worker-cuda' \
  'f usr/bin/pm-halide-worker-opencl' \
  'f usr/lib/PixelMaster/halide/Halide-LICENSE.txt' \
  'f usr/lib/PixelMaster/halide/cpu/aot-build-manifest.txt' \
  'f usr/lib/PixelMaster/halide/cuda/aot-build-manifest.txt' \
  'f usr/lib/PixelMaster/halide/opencl/aot-build-manifest.txt' \
  'f usr/lib/libpm_engine.so' \
  'f usr/lib/libpm_ai.so' \
  'f usr/share/applications/pixelmaster.desktop' \
  | sort >"$expected_bundle_entries"
find "$bundle_root" -mindepth 1 -printf '%y %P\n' | sort \
  >"$EVIDENCE_DIR/observed-bundle-entries.txt"
cmp -s "$expected_bundle_entries" "$EVIDENCE_DIR/observed-bundle-entries.txt" \
  || fail "Debian bundle contains an unexpected, missing, or non-regular entry"
grep -Fxq 'Exec=pixelmaster-qt %F' "$bundled_desktop" \
  || fail "Debian desktop entry does not launch the packaged app"
chmod 600 "$expected_bundle_entries" "$EVIDENCE_DIR/observed-bundle-entries.txt"
for executable in "$bundled_app" "$bundled_cuda_worker" "$bundled_opencl_worker" "$bundled_cpu_worker"; do
  [[ -x "$executable" ]] || fail "bundled executable is not executable: ${executable#"$bundle_root"}"
done
bundled_app_sha="$(sha256sum "$bundled_app" | awk '{print $1}')"
loose_app_build_id="$(readelf -n "$app_bin" | awk '/Build ID:/ { value = $3 } END { print value }')"
bundled_app_build_id="$(readelf -n "$bundled_app" | awk '/Build ID:/ { value = $3 } END { print value }')"
[[ -n "$loose_app_build_id" && "$bundled_app_build_id" == "$loose_app_build_id" ]] \
  || fail "bundled app does not match the release app Build ID"
[[ "$(sha256sum "$bundled_cuda_worker" | awk '{print $1}')" == "$worker_sha" ]] \
  || fail "bundled CUDA worker differs from release worker"
[[ "$(sha256sum "$bundled_opencl_worker" | awk '{print $1}')" == "$opencl_worker_sha" ]] \
  || fail "bundled OpenCL worker differs from release worker"
[[ "$(sha256sum "$bundled_cpu_worker" | awk '{print $1}')" == "$cpu_worker_sha" ]] \
  || fail "bundled CPU worker differs from release worker"
cmp -s "$bundled_cuda_manifest" "$backend_workers/aot-cuda/aot-build-manifest.txt" \
  || fail "bundled CUDA AOT manifest bytes differ"
cmp -s "$bundled_opencl_manifest" "$backend_workers/aot-opencl/aot-build-manifest.txt" \
  || fail "bundled OpenCL AOT manifest bytes differ"
cmp -s "$bundled_cpu_manifest" "$backend_workers/aot-cpu/aot-build-manifest.txt" \
  || fail "bundled CPU AOT manifest bytes differ"
cmp -s "$bundled_license" "$AOT_BUILD_DIR/Halide-LICENSE.txt" \
  || fail "bundled Halide license bytes differ"
for executable in "$bundled_cuda_worker" "$bundled_opencl_worker" "$bundled_cpu_worker" "$bundled_app"; do
  readelf -h "$executable" >/dev/null 2>&1 \
    || fail "bundled executable is not an ELF file: ${executable#"$bundle_root"}"
  if ldd "$executable" 2>/dev/null | grep -E 'libHalide|LLVM|wgpu|pollster|vulkan' >/dev/null; then
    fail "bundled executable dynamically links a forbidden library: ${executable#"$bundle_root"}"
  fi
  if nm -an "$executable" | grep -E 'LLVMInitialize|halide_compile|wgpu|pollster' >/dev/null; then
    fail "bundled executable contains forbidden compiler/JIT/wgpu symbols: ${executable#"$bundle_root"}"
  fi
done

log "[u8] launch smoke and backend fallback from extracted Debian app"
launch_log="$EVIDENCE_DIR/bundle-launch.log"
: >"$launch_log"
chmod 600 "$launch_log"
launch_case() {
  local name="$1" expected="$2" removals="$3" display="$4"
  local root home runtime xvfb_pid app_pid='' worker_pid=''
  root="$(mktemp -d "$TMP_ROOT/u8-bundle-$name.XXXXXX")"
  active_launch_root="$root"
  cp -a "$bundle_root/." "$root/"
  for backend in $removals; do rm -f "$root/usr/bin/pm-halide-worker-$backend"; done
  home="$(mktemp -d "$TMP_ROOT/u8-home-$name.XXXXXX")"
  runtime="$(mktemp -d "$TMP_ROOT/u8-runtime-$name.XXXXXX")"
  active_launch_home="$home"
  active_launch_runtime="$runtime"
  chmod 700 "$home" "$runtime"
  Xvfb "$display" -screen 0 1600x1000x24 >>"$launch_log" 2>&1 &
  xvfb_pid=$!
  active_xvfb_pid="$xvfb_pid"
  for _ in $(seq 1 50); do
    xdpyinfo -display "$display" >/dev/null 2>&1 && break
    sleep 0.1
  done
  xdpyinfo -display "$display" >/dev/null 2>&1 || fail "$name X server did not start"
  (
    cd "$home"
    exec setsid env -u PM_HALIDE_WORKER HOME="$home" XDG_RUNTIME_DIR="$runtime" \
      DISPLAY="$display" WEBKIT_DISABLE_DMABUF_RENDERER=1 WEBKIT_DISABLE_COMPOSITING_MODE=1 \
      "$root/usr/bin/pixelmaster-qt"
  ) >>"$launch_log" 2>&1 &
  app_pid=$!
  active_app_pid="$app_pid"
  for _ in $(seq 1 100); do
    kill -0 "$app_pid" 2>/dev/null || break
    for proc in /proc/[0-9]*; do
      exe="$(readlink "$proc/exe" 2>/dev/null || true)"
      if [[ "$exe" == "/memfd:pm-halide-worker-$expected (deleted)" ]]; then
        worker_pid="${proc##*/}"
        break 2
      fi
    done
    sleep 0.1
  done
  [[ -n "$worker_pid" ]] || fail "$name did not select the $expected backend worker"
  kill -0 "$app_pid" 2>/dev/null || fail "$name app exited during launch smoke"
  DISPLAY="$display" xwininfo -root -tree 2>/dev/null | grep -Fq '"PixelMaster"' \
    || fail "$name did not publish a PixelMaster window"
  printf '%s_backend=%s\n' "$name" "$expected" >>"$EVIDENCE_DIR/bundle-launch-attestation.txt"
  kill -TERM -- "-$app_pid" 2>/dev/null || true
  kill -TERM "$xvfb_pid" 2>/dev/null || true
  wait "$app_pid" 2>/dev/null || true
  wait "$xvfb_pid" 2>/dev/null || true
  rm -rf "$root" "$home" "$runtime"
  active_launch_root=''
  active_launch_home=''
  active_launch_runtime=''
  active_xvfb_pid=''
  active_app_pid=''
}
: >"$EVIDENCE_DIR/bundle-launch-attestation.txt"
printf '%s\n' \
  'bundle_launch=PASS' \
  'environment_worker_override=unset' \
  "bundled_app_sha256=$bundled_app_sha" \
  "app_build_id=$bundled_app_build_id" \
  'selection_order=CUDA->OpenCL->CPU' \
  >>"$EVIDENCE_DIR/bundle-launch-attestation.txt"
opencl_runtime_available="$(cut -d= -f2 "$backend_workers/runtime-opencl.txt")"
[[ "$opencl_runtime_available" == true || "$opencl_runtime_available" == false ]] \
  || fail "invalid OpenCL runtime availability attestation"
if [[ "$opencl_runtime_available" == true ]]; then
  no_cuda_backend=opencl
  no_cuda_removals='cuda'
else
  no_cuda_backend=cpu
  no_cuda_removals='cuda'
fi
launch_case full cuda '' :94
launch_case no_cuda "$no_cuda_backend" "$no_cuda_removals" :95
launch_case cpu_only cpu 'cuda opencl' :96
printf 'opencl_runtime_available=%s\n' "$opencl_runtime_available" \
  >>"$EVIDENCE_DIR/bundle-launch-attestation.txt"
printf 'application_window=PASS\n' >>"$EVIDENCE_DIR/bundle-launch-attestation.txt"
chmod 600 "$EVIDENCE_DIR/bundle-launch-attestation.txt"
cleanup_release_runtime
trap cleanup_backend_stage EXIT

# --- package content expectations ---
{
  printf 'required_artifacts\n'
  printf '  workers=pm-halide-worker-cuda,pm-halide-worker-opencl,pm-halide-worker-cpu\n'
  printf '  manifests=halide/{cuda,opencl,cpu}/aot-build-manifest.txt\n'
  printf '  halide_notice=Halide-LICENSE.txt\n'
  printf 'selection_order=CUDA->OpenCL->CPU\n'
  printf 'build_time_authority\n'
  printf '  linked_archive=libpm_halide_u1.a\n'
  printf 'forbidden\n'
  printf '  libHalide\n'
  printf '  LLVM\n'
  printf '  JIT/generators/RunGen/autoscheduler\n'
  printf '  wgpu/wgpu-hal/pollster/WGSL\n'
} >"$EVIDENCE_DIR/package-policy.txt"
chmod 600 "$EVIDENCE_DIR/package-policy.txt"
if [[ ! -f "$AOT_BUILD_DIR/Halide-LICENSE.txt" ]]; then
  fail "AOT tree missing Halide-LICENSE.txt"
fi
cp "$backend_workers/aot-cuda/aot-build-manifest.txt" "$EVIDENCE_DIR/aot-build-manifest-cuda.txt"
cp "$backend_workers/aot-opencl/aot-build-manifest.txt" "$EVIDENCE_DIR/aot-build-manifest-opencl.txt"
cp "$backend_workers/aot-cpu/aot-build-manifest.txt" "$EVIDENCE_DIR/aot-build-manifest-cpu.txt"
cp "$AOT_BUILD_DIR/Halide-LICENSE.txt" "$EVIDENCE_DIR/Halide-LICENSE.txt"
chmod 600 "$EVIDENCE_DIR"/aot-build-manifest-*.txt "$EVIDENCE_DIR/Halide-LICENSE.txt"

# --- fault / process smoke ---
log "[u8] feature-on worker process smoke (fault/protocol contracts)"
# Race-barrier process contracts require debug_assertions; the release worker
# binary above remains the packaging authority.
export PM_HALIDE_WORKER="$worker"
export PM_HALIDE_AOT_BUILD_DIR="$AOT_BUILD_DIR"
if ! cargo test --manifest-path src-tauri/Cargo.toml \
  -p pm-halide-worker --features halide-aot --test worker_smoke \
  -- --nocapture --test-threads=1 \
  >"$EVIDENCE_DIR/worker-smoke.log" 2>&1; then
  tail -120 "$EVIDENCE_DIR/worker-smoke.log" >&2
  fail "feature-on worker smoke failed"
fi
chmod 600 "$EVIDENCE_DIR/worker-smoke.log"
if ! grep -F 'test result: ok. 33 passed; 0 failed' "$EVIDENCE_DIR/worker-smoke.log" >/dev/null; then
  fail "worker smoke log missing exact 33-test pass marker"
fi
log "[u8] worker smoke passed"

log "[u8] CUDA product Halide process smoke"
if ! cargo test --manifest-path src-tauri/Cargo.toml \
  -p pm-engine --release --test product_halide_smoke \
  -- --nocapture --test-threads=1 \
  >"$EVIDENCE_DIR/product-smoke.log" 2>&1; then
  tail -80 "$EVIDENCE_DIR/product-smoke.log" >&2
  fail "CUDA product Halide smoke failed"
fi
chmod 600 "$EVIDENCE_DIR/product-smoke.log"
log "[u8] CUDA product smoke passed"

log "[u8] CPU product preview/export smoke"
if ! PM_HALIDE_WORKER="$cpu_worker" cargo test --manifest-path src-tauri/Cargo.toml \
  -p pm-engine --release --test product_halide_smoke \
  -- --nocapture --test-threads=1 \
  >"$EVIDENCE_DIR/product-smoke-cpu.log" 2>&1; then
  tail -80 "$EVIDENCE_DIR/product-smoke-cpu.log" >&2
  fail "CPU product Halide smoke failed"
fi
chmod 600 "$EVIDENCE_DIR/product-smoke-cpu.log"
log "[u8] CPU product smoke passed"

if [[ "$opencl_runtime_available" == true ]]; then
  log "[u8] OpenCL product preview/export smoke"
  if ! PM_HALIDE_WORKER="$opencl_worker" cargo test --manifest-path src-tauri/Cargo.toml \
    -p pm-engine --release --test product_halide_smoke \
    -- --nocapture --test-threads=1 \
    >"$EVIDENCE_DIR/product-smoke-opencl.log" 2>&1; then
    tail -80 "$EVIDENCE_DIR/product-smoke-opencl.log" >&2
    fail "available OpenCL backend failed product smoke"
  fi
  chmod 600 "$EVIDENCE_DIR/product-smoke-opencl.log"
  log "[u8] OpenCL product smoke passed"
fi

# Privacy: no private corpus absolute paths in evidence.
if [[ -n "${PM_RAW_CORPUS:-}" ]]; then
  if find "$EVIDENCE_DIR" -type f -print0 | xargs -0 grep -IlF -- "$PM_RAW_CORPUS" 2>/dev/null | grep . >/dev/null; then
    fail "private RAW corpus path leaked into U8 evidence"
  fi
fi

{
  printf 'U8_RELEASE_GATE_PASS\n'
  printf 'head_commit=%s\n' "$(git rev-parse HEAD)"
  printf 'worker_sha256=%s\n' "$worker_sha"
  printf 'opencl_worker_sha256=%s\n' "$opencl_worker_sha"
  printf 'cpu_worker_sha256=%s\n' "$cpu_worker_sha"
  printf 'backend_selection=CUDA->OpenCL->CPU\n'
  printf 'cpu_product_smoke=PASS\n'
  printf 'opencl_runtime_available=%s\n' "$opencl_runtime_available"
  printf 'tonecheck_sha256=%s\n' "$tonecheck_sha"
  printf 'app_sha256=%s\n' "$app_sha"
  printf 'gpu_index=%s\n' "$gpu_index"
  printf 'gpu_name=%s\n' "$gpu_name"
  printf 'gpu_uuid=%s\n' "$gpu_uuid"
  printf 'cuda_probe_uuid=%s\n' "$expected_cuda_uuid"
  printf 'driver_version=%s\n' "$gpu_driver"
  printf 'compute_capability=%s\n' "$gpu_cc"
  printf 'bundle_format=deb\n'
  printf 'bundle_sha256=%s\n' "$deb_sha"
  printf 'bundled_app_sha256=%s\n' "$bundled_app_sha"
  printf 'bundle_launch=PASS\n'
  printf 'aot_build_dir=%s\n' "$AOT_BUILD_DIR"
} >"$EVIDENCE_DIR/gate-summary.txt"
find "$EVIDENCE_DIR" -type d -exec chmod 700 {} +
find "$EVIDENCE_DIR" -type f -exec chmod 600 {} +
stage_committed=true
cleanup_backend_stage
trap - EXIT
log "[u8] all release packaging/fault gates passed"
printf '%s\n' "Halide U8 release packaging and fault gate passed ($EVIDENCE_DIR)"
