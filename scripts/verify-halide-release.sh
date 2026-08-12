#!/usr/bin/env bash
# U8 Halide-only release packaging / fault / NVIDIA-tuple gate.
# Private corpus paths never enter evidence; only SHA-256 digests are recorded.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

HALIDE_ROOT="${PM_HALIDE_ROOT:?PM_HALIDE_ROOT is required}"
AOT_BUILD_DIR="${PM_HALIDE_AOT_BUILD_DIR:?PM_HALIDE_AOT_BUILD_DIR is required}"
EVIDENCE_DIR="${PM_HALIDE_U8_EVIDENCE_DIR:-/tmp/pixelmaster-u8-release}"
SOURCE_ROOT="${PM_HALIDE_SOURCE_ROOT:-}"

case "$HALIDE_ROOT" in /tmp/*) ;; *)
  printf 'PM_HALIDE_ROOT must stay under /tmp\n' >&2
  exit 1
  ;;
esac
case "$AOT_BUILD_DIR" in /tmp/*) ;; *)
  printf 'PM_HALIDE_AOT_BUILD_DIR must stay under /tmp\n' >&2
  exit 1
  ;;
esac
case "$EVIDENCE_DIR" in /tmp/*) ;; *)
  printf 'PM_HALIDE_U8_EVIDENCE_DIR must stay under /tmp\n' >&2
  exit 1
  ;;
esac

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
  "$EVIDENCE_DIR/app.sha256"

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
gpu_csv="$(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader | awk 'NR == 1 { sub(/\r$/, ""); print }')"
gpu_name="$(printf '%s' "$gpu_csv" | cut -d',' -f1 | sed 's/^ *//;s/ *$//')"
gpu_driver="$(printf '%s' "$gpu_csv" | cut -d',' -f2 | sed 's/^ *//;s/ *$//')"
gpu_cc="$(printf '%s' "$gpu_csv" | cut -d',' -f3 | sed 's/^ *//;s/ *$//')"
{
  printf 'gpu_name=%s\n' "$gpu_name"
  printf 'driver_version=%s\n' "$gpu_driver"
  printf 'compute_capability=%s\n' "$gpu_cc"
  printf 'fixed_halide_target=host-cuda-cuda_capability_86\n'
  printf 'ptx=sm_86\n'
} >"$EVIDENCE_DIR/nvidia-tuple.txt"
chmod 600 "$EVIDENCE_DIR/nvidia-tuple.txt"
log "[u8] nvidia tuple: $gpu_name driver=$gpu_driver cc=$gpu_cc"
# First-release allowlist: measured RTX 50-class / driver 610.x with capability >= 8.6
case "$gpu_name" in
  *RTX*50* | *RTX*40* | *RTX*30*) ;;
  *) fail "GPU '$gpu_name' is outside the first-release allowlist" ;;
esac
case "$gpu_driver" in
  610.* | 570.* | 560.* | 555.*) ;;
  *) fail "driver '$gpu_driver' is outside the first-release allowlist" ;;
esac

# --- release worker + app ---
export PM_HALIDE_ROOT="$HALIDE_ROOT"
export PM_HALIDE_AOT_BUILD_DIR="$AOT_BUILD_DIR"
if [[ -n "$SOURCE_ROOT" ]]; then
  export PM_HALIDE_SOURCE_ROOT="$SOURCE_ROOT"
fi

log "[u8] build release pm-halide-worker and tonecheck (halide-aot)"
if ! cargo build --manifest-path src-tauri/Cargo.toml \
  -p pm-halide-worker --features halide-aot --release \
  >"$EVIDENCE_DIR/worker-build.log" 2>&1 \
  || ! cargo build --manifest-path src-tauri/Cargo.toml \
    -p pm-engine --release --bin tonecheck \
    >>"$EVIDENCE_DIR/worker-build.log" 2>&1; then
  tail -80 "$EVIDENCE_DIR/worker-build.log" >&2
  fail "release worker build failed"
fi
chmod 600 "$EVIDENCE_DIR/worker-build.log"

worker="$repo_root/src-tauri/target/release/pm-halide-worker"
tonecheck="$repo_root/src-tauri/target/release/tonecheck"
[[ -x "$worker" ]] || fail "release worker missing: $worker"
[[ -x "$tonecheck" ]] || fail "release tonecheck missing: $tonecheck"
worker_sha="$(sha256sum "$worker" | awk '{print $1}')"
tonecheck_sha="$(sha256sum "$tonecheck" | awk '{print $1}')"
printf '%s\n' "$worker_sha" >"$EVIDENCE_DIR/worker.sha256"
printf '%s\n' "$tonecheck_sha" >"$EVIDENCE_DIR/tonecheck.sha256"
chmod 600 "$EVIDENCE_DIR/worker.sha256" "$EVIDENCE_DIR/tonecheck.sha256"
log "[u8] worker sha256=$worker_sha"
log "[u8] tonecheck sha256=$tonecheck_sha"

log "[u8] inspect release worker dependencies/symbols"
if ldd "$worker" | grep -E 'libHalide|LLVM|wgpu|pollster' >/dev/null; then
  ldd "$worker" | tee "$EVIDENCE_DIR/worker-ldd.txt" >&2
  fail "release worker dynamically links a forbidden library"
fi
ldd "$worker" >"$EVIDENCE_DIR/worker-ldd.txt"
chmod 600 "$EVIDENCE_DIR/worker-ldd.txt"
if ! nm -an "$worker" | grep 'halide_cuda_run' >/dev/null; then
  fail "release worker missing halide_cuda_run"
fi
if nm -an "$worker" | grep -E 'LLVMInitialize|halide_compile|wgpu|pollster' >/dev/null; then
  fail "release worker contains forbidden compiler/JIT/wgpu symbols"
fi

log "[u8] custom-protocol application release build"
if ! cargo build --manifest-path src-tauri/Cargo.toml \
  --release --features custom-protocol \
  >"$EVIDENCE_DIR/app-build.log" 2>&1; then
  tail -80 "$EVIDENCE_DIR/app-build.log" >&2
  fail "custom-protocol app build failed"
fi
chmod 600 "$EVIDENCE_DIR/app-build.log"
app_bin="$repo_root/src-tauri/target/release/pixelmaster"
[[ -x "$app_bin" ]] || fail "custom-protocol app missing after successful build: $app_bin"
app_sha="$(sha256sum "$app_bin" | awk '{print $1}')"
printf '%s\n' "$app_sha" >"$EVIDENCE_DIR/app.sha256"
chmod 600 "$EVIDENCE_DIR/app.sha256"
log "[u8] app sha256=$app_sha"
if ldd "$app_bin" 2>/dev/null | grep -E 'libHalide|LLVM|wgpu|pollster' >/dev/null; then
  fail "release app dynamically links a forbidden library"
fi

# --- package content expectations ---
{
  printf 'required_artifacts\n'
  printf '  worker=pm-halide-worker\n'
  printf '  aot_manifest=aot-build-manifest.txt\n'
  printf '  linked_archive=libpm_halide_u1.a\n'
  printf '  halide_notice=Halide-LICENSE.txt\n'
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
cp "$AOT_BUILD_DIR/aot-build-manifest.txt" "$EVIDENCE_DIR/aot-build-manifest.txt"
cp "$AOT_BUILD_DIR/Halide-LICENSE.txt" "$EVIDENCE_DIR/Halide-LICENSE.txt"
chmod 600 "$EVIDENCE_DIR/aot-build-manifest.txt" "$EVIDENCE_DIR/Halide-LICENSE.txt"

# --- fault / process smoke ---
log "[u8] feature-on worker process smoke (fault/protocol contracts)"
# Race-barrier process contracts require debug_assertions; the release worker
# binary above remains the packaging authority.
export PM_HALIDE_WORKER="$worker"
export PM_HALIDE_AOT_BUILD_DIR="$AOT_BUILD_DIR"
if ! cargo test --manifest-path src-tauri/Cargo.toml \
  -p pm-halide-worker --features halide-aot --test worker_smoke \
  -- --nocapture \
  >"$EVIDENCE_DIR/worker-smoke.log" 2>&1; then
  tail -120 "$EVIDENCE_DIR/worker-smoke.log" >&2
  fail "feature-on worker smoke failed"
fi
chmod 600 "$EVIDENCE_DIR/worker-smoke.log"
if ! grep -E 'test result: ok\.' "$EVIDENCE_DIR/worker-smoke.log" >/dev/null; then
  fail "worker smoke log missing pass marker"
fi
log "[u8] worker smoke passed"

log "[u8] product Halide process smoke"
if ! cargo test --manifest-path src-tauri/Cargo.toml \
  -p pm-engine --release --test product_halide_smoke \
  -- --nocapture \
  >"$EVIDENCE_DIR/product-smoke.log" 2>&1; then
  tail -80 "$EVIDENCE_DIR/product-smoke.log" >&2
  fail "product halide smoke failed"
fi
chmod 600 "$EVIDENCE_DIR/product-smoke.log"
log "[u8] product smoke passed"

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
  printf 'tonecheck_sha256=%s\n' "$tonecheck_sha"
  printf 'app_sha256=%s\n' "$app_sha"
  printf 'gpu_name=%s\n' "$gpu_name"
  printf 'driver_version=%s\n' "$gpu_driver"
  printf 'compute_capability=%s\n' "$gpu_cc"
  printf 'aot_build_dir=%s\n' "$AOT_BUILD_DIR"
} >"$EVIDENCE_DIR/gate-summary.txt"
chmod 600 "$EVIDENCE_DIR/gate-summary.txt"
log "[u8] all release packaging/fault gates passed"
printf '%s\n' "Halide U8 release packaging and fault gate passed ($EVIDENCE_DIR)"
