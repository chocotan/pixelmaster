#!/usr/bin/env bash
# Read-only U8 aggregate qualification. Run only after all build-sensitive gates,
# with verify-halide-protocol.sh deliberately last among commands that touch Cargo targets.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"

AOT_BUILD_DIR="${PM_HALIDE_AOT_BUILD_DIR:?PM_HALIDE_AOT_BUILD_DIR is required}"
RELEASE_DIR="${PM_HALIDE_U8_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/release-gate}"
SONY_DIR="${PM_HALIDE_U8_SONY_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/sony-matrix}"
LONG_DIR="${PM_HALIDE_U8_LONG_SESSION_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/long-session}"
UI_INITIAL_DIR="${PM_HALIDE_U8_UI_INITIAL_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/ui-initial-source}"
UI_EXISTING_DIR="${PM_HALIDE_U8_UI_EXISTING_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/ui-lifecycle}"
PROTOCOL_DIR="${PM_HALIDE_U2_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/final-protocol}"
REVIEW_FILE="${PM_HALIDE_U8_FINAL_REVIEW:-$PM_BUILD_ROOT/evidence/final-review.md}"
OUTPUT_DIR="${PM_HALIDE_U8_FINAL_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/final}"

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

canonical_build_dir() {
  local name="$1" value="$2" resolved
  resolved="$(pm_require_build_path "$name" "$value")" || fail "$name must resolve below PM_BUILD_ROOT"
  printf '%s\n' "$resolved"
}

canonical_mutable_build_dir() {
  local name="$1" value="$2" resolved
  resolved="$(pm_require_mutable_build_path "$name" "$value")" \
    || fail "$name must resolve to mutable storage below PM_BUILD_ROOT"
  printf '%s\n' "$resolved"
}

require_file() {
  [[ -f "$1" && ! -L "$1" ]] || fail "missing or symlinked file: $1"
}

require_line() {
  grep -Fxq -- "$2" "$1" || fail "$1 lacks exact line: $2"
}

kv() {
  local file="$1" key="$2" value
  value="$(awk -F= -v key="$key" '$1 == key { print substr($0, length(key) + 2); exit }' "$file")"
  [[ -n "$value" ]] || fail "$file lacks $key"
  printf '%s\n' "$value"
}

require_private_modes() {
  local dir="$1"
  [[ -d "$dir" && ! -L "$dir" ]] || fail "missing or symlinked evidence directory: $dir"
  if find "$dir" -type d ! -perm 0700 -print -quit | grep -q .; then
    fail "evidence directory mode differs from 0700 under $dir"
  fi
  if find "$dir" -type f ! -perm 0600 -print -quit | grep -q .; then
    fail "evidence file mode differs from 0600 under $dir"
  fi
}

AOT_BUILD_DIR="$(canonical_build_dir PM_HALIDE_AOT_BUILD_DIR "$AOT_BUILD_DIR")"
RELEASE_DIR="$(canonical_mutable_build_dir PM_HALIDE_U8_EVIDENCE_DIR "$RELEASE_DIR")"
SONY_DIR="$(canonical_mutable_build_dir PM_HALIDE_U8_SONY_EVIDENCE_DIR "$SONY_DIR")"
LONG_DIR="$(canonical_mutable_build_dir PM_HALIDE_U8_LONG_SESSION_EVIDENCE_DIR "$LONG_DIR")"
UI_INITIAL_DIR="$(canonical_mutable_build_dir PM_HALIDE_U8_UI_INITIAL_EVIDENCE_DIR "$UI_INITIAL_DIR")"
UI_EXISTING_DIR="$(canonical_mutable_build_dir PM_HALIDE_U8_UI_EXISTING_EVIDENCE_DIR "$UI_EXISTING_DIR")"
PROTOCOL_DIR="$(canonical_mutable_build_dir PM_HALIDE_U2_EVIDENCE_DIR "$PROTOCOL_DIR")"
OUTPUT_DIR="$(canonical_mutable_build_dir PM_HALIDE_U8_FINAL_EVIDENCE_DIR "$OUTPUT_DIR")"
REVIEW_FILE="$(pm_require_mutable_build_path PM_HALIDE_U8_FINAL_REVIEW "$REVIEW_FILE")" \
  || fail "PM_HALIDE_U8_FINAL_REVIEW must resolve to mutable storage below PM_BUILD_ROOT"

for dir in "$RELEASE_DIR" "$SONY_DIR" "$LONG_DIR" "$UI_INITIAL_DIR" "$UI_EXISTING_DIR" "$PROTOCOL_DIR"; do
  require_private_modes "$dir"
done
require_file "$REVIEW_FILE"
[[ "$(stat -c %a "$REVIEW_FILE")" == 600 ]] || fail "final review mode differs from 0600"

release_summary="$RELEASE_DIR/gate-summary.txt"
sony_summary="$SONY_DIR/gate-summary.txt"
long_summary="$LONG_DIR/gate-summary.txt"
ui_initial_summary="$UI_INITIAL_DIR/gate-summary.txt"
ui_existing_summary="$UI_EXISTING_DIR/gate-summary.txt"
protocol_summary="$PROTOCOL_DIR/gate-summary.txt"
protocol_manifest="$PROTOCOL_DIR/evidence-manifest.txt"
protocol_report="$PROTOCOL_DIR/report.json"
for file in "$release_summary" "$sony_summary" "$long_summary" "$ui_initial_summary" \
  "$ui_existing_summary" "$protocol_summary" "$protocol_manifest" "$protocol_report"; do
  require_file "$file"
done

require_line "$release_summary" U8_RELEASE_GATE_PASS
require_line "$sony_summary" U8_SONY_MATRIX_PASS
require_line "$long_summary" U8_LONG_SESSION_PASS
require_line "$ui_initial_summary" U8_UI_INITIAL_SOURCE_RECOVERY_PASS
require_line "$ui_existing_summary" U8_UI_RENDERER_LIFECYCLE_PASS
for line in aot-worker-tests=passed aot-process-render=passed contract-tests=passed \
  process-build=passed fault-smoke=passed; do
  require_line "$protocol_summary" "$line"
done
[[ "$(tail -n 1 "$REVIEW_FILE")" == 'P0/P1: none' ]] || fail "final review does not end P0/P1: none"

head_commit="$(git rev-parse HEAD)"
for summary in "$release_summary" "$sony_summary" "$long_summary" "$ui_initial_summary" "$ui_existing_summary"; do
  [[ "$(kv "$summary" head_commit)" == "$head_commit" ]] || fail "evidence is from another commit: $summary"
done
[[ "$(kv "$protocol_manifest" head_commit)" == "$head_commit" ]] || fail "protocol evidence is from another commit"
require_line "$REVIEW_FILE" "head_commit=$head_commit"

release_tonecheck="$repo_root/src-tauri/target/release/tonecheck"
release_app="$repo_root/src-tauri/target/release/pixelmaster"
debug_worker="$repo_root/src-tauri/target/debug/pm-halide-worker"
debug_app="$repo_root/src-tauri/target/debug/pixelmaster"
protocol_client="$repo_root/src-tauri/target/debug/halideprotocol"
aot_manifest="$AOT_BUILD_DIR/aot-build-manifest.txt"
for file in "$release_tonecheck" "$release_app" "$debug_worker" "$debug_app" "$protocol_client" "$aot_manifest" \
  "$RELEASE_DIR/worker.sha256" "$RELEASE_DIR/worker-opencl.sha256" "$RELEASE_DIR/worker-cpu.sha256" \
  "$RELEASE_DIR/tonecheck.sha256" "$RELEASE_DIR/app.sha256" \
  "$RELEASE_DIR/bundle.sha256" "$RELEASE_DIR/pixelmaster.deb" \
  "$RELEASE_DIR/bundle-launch-attestation.txt" \
  "$RELEASE_DIR/aot-build-manifest-cuda.txt" "$RELEASE_DIR/aot-build-manifest-opencl.txt" \
  "$RELEASE_DIR/aot-build-manifest-cpu.txt"; do
  require_file "$file"
done

release_worker_sha="$(tr -d '[:space:]' <"$RELEASE_DIR/worker.sha256")"
release_opencl_worker_sha="$(tr -d '[:space:]' <"$RELEASE_DIR/worker-opencl.sha256")"
release_cpu_worker_sha="$(tr -d '[:space:]' <"$RELEASE_DIR/worker-cpu.sha256")"
release_tonecheck_sha="$(sha256sum "$release_tonecheck" | awk '{print $1}')"
release_app_sha="$(sha256sum "$release_app" | awk '{print $1}')"
release_bundle_sha="$(sha256sum "$RELEASE_DIR/pixelmaster.deb" | awk '{print $1}')"
aot_manifest_sha="$(sha256sum "$aot_manifest" | awk '{print $1}')"
[[ "$release_worker_sha" =~ ^[0-9a-f]{64}$ ]] || fail "invalid CUDA worker evidence hash"
[[ "$release_opencl_worker_sha" =~ ^[0-9a-f]{64}$ ]] || fail "invalid OpenCL worker evidence hash"
[[ "$release_cpu_worker_sha" =~ ^[0-9a-f]{64}$ ]] || fail "invalid CPU worker evidence hash"
[[ "$(tr -d '[:space:]' <"$RELEASE_DIR/tonecheck.sha256")" == "$release_tonecheck_sha" ]] || fail "release tonecheck evidence mismatch"
[[ "$(tr -d '[:space:]' <"$RELEASE_DIR/app.sha256")" == "$release_app_sha" ]] || fail "release app evidence mismatch"
[[ "$(tr -d '[:space:]' <"$RELEASE_DIR/bundle.sha256")" == "$release_bundle_sha" ]] || fail "release bundle evidence mismatch"
[[ "$(kv "$release_summary" bundle_sha256)" == "$release_bundle_sha" ]] || fail "release summary bundle mismatch"
require_line "$release_summary" bundle_format=deb
require_line "$release_summary" bundle_launch=PASS
require_line "$release_summary" 'gpu_index=0'
require_line "$release_summary" 'gpu_name=NVIDIA GeForce RTX 5090'
require_line "$release_summary" 'driver_version=610.57.04'
require_line "$release_summary" 'compute_capability=12.0'
release_gpu_uuid="$(kv "$release_summary" gpu_uuid)"
release_cuda_probe_uuid="$(kv "$release_summary" cuda_probe_uuid)"
[[ "$(printf '%s' "$release_gpu_uuid" | sed 's/^GPU-//;s/-//g' | tr '[:upper:]' '[:lower:]')" == "$release_cuda_probe_uuid" ]] \
  || fail "release CUDA probe UUID differs from nvidia-smi ordinal zero"
jq -e --arg uuid "$release_cuda_probe_uuid" '
  .kind == "probe" and
  .identity.backend == "cuda" and
  .identity.device_index == 0 and
  .identity.uuid == $uuid and
  .identity.name == "NVIDIA GeForce RTX 5090" and
  .identity.compute_capability_major == 12 and
  .identity.compute_capability_minor == 0 and
  .identity.nvidia_kernel_driver == "610.57.04" and
  .identity.device_vendor == "NVIDIA" and
  .identity.device_type == "gpu"
' "$RELEASE_DIR/backend-workers/probe-cuda.json" >/dev/null \
  || fail "release CUDA probe identity is not bound to the reference tuple"
jq -e '
  .bundle.active == false
' "$repo_root/src-tauri/tauri.conf.json" >/dev/null || fail "base Tauri config must not require ignored release staging"
jq -e '
  .bundle.active == true and
  .bundle.targets == ["deb"] and
  .bundle.externalBin == [
    "binaries/pm-halide-worker-cuda",
    "binaries/pm-halide-worker-opencl",
    "binaries/pm-halide-worker-cpu"
  ] and
  .bundle.resources["bundle/halide/cuda/aot-build-manifest.txt"] == "halide/cuda/aot-build-manifest.txt" and
  .bundle.resources["bundle/halide/opencl/aot-build-manifest.txt"] == "halide/opencl/aot-build-manifest.txt" and
  .bundle.resources["bundle/halide/cpu/aot-build-manifest.txt"] == "halide/cpu/aot-build-manifest.txt" and
  .bundle.resources["bundle/halide/Halide-LICENSE.txt"] == "halide/Halide-LICENSE.txt"
' "$repo_root/src-tauri/tauri.release.conf.json" >/dev/null || fail "release Tauri bundle contract differs"
for line in bundle_launch=PASS environment_worker_override=unset \
  'selection_order=CUDA->OpenCL->CPU' full_backend=cuda cpu_only_backend=cpu \
  application_window=PASS; do
  require_line "$RELEASE_DIR/bundle-launch-attestation.txt" "$line"
done
bundle_check_root="$(mktemp -d "$PM_BUILD_TMP/u8-final-bundle.XXXXXX")"
trap 'rm -rf "$bundle_check_root"' EXIT
dpkg-deb --extract "$RELEASE_DIR/pixelmaster.deb" "$bundle_check_root"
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
  'f usr/bin/pixelmaster' \
  'f usr/bin/pm-halide-worker-cpu' \
  'f usr/bin/pm-halide-worker-cuda' \
  'f usr/bin/pm-halide-worker-opencl' \
  'f usr/lib/PixelMaster/halide/Halide-LICENSE.txt' \
  'f usr/lib/PixelMaster/halide/cpu/aot-build-manifest.txt' \
  'f usr/lib/PixelMaster/halide/cuda/aot-build-manifest.txt' \
  'f usr/lib/PixelMaster/halide/opencl/aot-build-manifest.txt' \
  'f usr/share/applications/PixelMaster.desktop' \
  | sort >"$bundle_check_root/expected-entries.txt"
find "$bundle_check_root" -mindepth 1 \
  ! -name expected-entries.txt ! -name observed-entries.txt -printf '%y %P\n' \
  | sort >"$bundle_check_root/observed-entries.txt"
cmp -s "$bundle_check_root/expected-entries.txt" "$bundle_check_root/observed-entries.txt" \
  || fail "final bundle contains an unexpected, missing, or non-regular entry"
[[ "$(sha256sum "$bundle_check_root/usr/bin/pm-halide-worker-cuda" | awk '{print $1}')" == "$release_worker_sha" ]] \
  || fail "final bundle CUDA worker differs from release authority"
[[ "$(sha256sum "$bundle_check_root/usr/bin/pm-halide-worker-opencl" | awk '{print $1}')" == "$release_opencl_worker_sha" ]] \
  || fail "final bundle OpenCL worker differs from release authority"
[[ "$(sha256sum "$bundle_check_root/usr/bin/pm-halide-worker-cpu" | awk '{print $1}')" == "$release_cpu_worker_sha" ]] \
  || fail "final bundle CPU worker differs from release authority"
[[ "$(sha256sum "$bundle_check_root/usr/bin/pixelmaster" | awk '{print $1}')" == "$(kv "$release_summary" bundled_app_sha256)" ]] \
  || fail "final bundle app differs from release summary"
cmp -s "$bundle_check_root/usr/lib/PixelMaster/halide/cuda/aot-build-manifest.txt" \
  "$RELEASE_DIR/aot-build-manifest-cuda.txt" || fail "final bundle CUDA AOT manifest differs"
cmp -s "$bundle_check_root/usr/lib/PixelMaster/halide/opencl/aot-build-manifest.txt" \
  "$RELEASE_DIR/aot-build-manifest-opencl.txt" || fail "final bundle OpenCL AOT manifest differs"
cmp -s "$bundle_check_root/usr/lib/PixelMaster/halide/cpu/aot-build-manifest.txt" \
  "$RELEASE_DIR/aot-build-manifest-cpu.txt" || fail "final bundle CPU AOT manifest differs"
cmp -s "$bundle_check_root/usr/lib/PixelMaster/halide/Halide-LICENSE.txt" "$AOT_BUILD_DIR/Halide-LICENSE.txt" \
  || fail "final bundle Halide license differs"
grep -Fxq 'Exec=pixelmaster' "$bundle_check_root/usr/share/applications/PixelMaster.desktop" \
  || fail "final bundle desktop entry does not launch the packaged app"
for executable in \
  "$bundle_check_root/usr/bin/pixelmaster" \
  "$bundle_check_root/usr/bin/pm-halide-worker-cuda" \
  "$bundle_check_root/usr/bin/pm-halide-worker-opencl" \
  "$bundle_check_root/usr/bin/pm-halide-worker-cpu"; do
  readelf -h "$executable" >/dev/null 2>&1 || fail "final bundle contains a non-ELF executable"
  if ldd "$executable" 2>/dev/null | grep -E 'libHalide|LLVM|wgpu|pollster|vulkan' >/dev/null; then
    fail "final bundled executable dynamically links a forbidden library"
  fi
  if nm -an "$executable" | grep -E 'LLVMInitialize|halide_compile|wgpu|pollster' >/dev/null; then
    fail "final bundled executable contains forbidden compiler/JIT/wgpu symbols"
  fi
done
rm -rf "$bundle_check_root"
trap - EXIT
[[ "$(kv "$release_summary" worker_sha256)" == "$release_worker_sha" ]] || fail "release summary worker mismatch"
[[ "$(kv "$release_summary" tonecheck_sha256)" == "$release_tonecheck_sha" ]] || fail "release summary tonecheck mismatch"
[[ "$(kv "$release_summary" app_sha256)" == "$release_app_sha" ]] || fail "release summary app mismatch"
[[ "$(kv "$sony_summary" tonecheck_sha256)" == "$release_tonecheck_sha" ]] || fail "Sony summary tonecheck mismatch"
[[ "$(kv "$sony_summary" worker_sha256)" == "$release_worker_sha" ]] || fail "Sony summary worker mismatch"
[[ "$(kv "$long_summary" worker_sha256)" == "$release_worker_sha" ]] || fail "long-session summary worker mismatch"
cmp -s "$aot_manifest" "$RELEASE_DIR/aot-build-manifest-cuda.txt" || fail "packaged CUDA AOT manifest bytes differ"
[[ "$(kv "$sony_summary" aot_manifest_sha256)" == "$aot_manifest_sha" ]] || fail "Sony AOT manifest mismatch"
[[ "$(kv "$long_summary" aot_manifest_sha256)" == "$aot_manifest_sha" ]] || fail "long-session AOT manifest mismatch"

[[ "$(kv "$sony_summary" matrix_count)" == 12 ]] || fail "Sony matrix count differs from 12"
[[ "$(kv "$sony_summary" width)" == 4096 ]] || fail "Sony qualification width differs"
[[ "$(kv "$sony_summary" height)" == 6141 ]] || fail "Sony qualification height differs"
[[ "$(kv "$sony_summary" pixels)" == 25153536 ]] || fail "Sony qualification pixel count differs"
[[ "$(kv "$sony_summary" gate_passed)" == True ]] || fail "Sony qualification gate is not true"
python3 - "$(kv "$sony_summary" measured_total_p95_ms)" "$(kv "$sony_summary" budget_ms)" <<'PY'
import sys
p95, budget = map(float, sys.argv[1:])
if p95 > budget or budget != 50.0:
    raise SystemExit(f"Sony qualification p95/budget invalid: {p95}/{budget}")
PY

for expected in \
  sidecar_recovery_passed=True initial_source_recovery_passed=True photo_count=50 update_count=500 render_count=501 \
  source_identity_count=50 worker_pid_count=1 worker_restart_count=0 \
  distinct_final_frame_sha256_count=50; do
  require_line "$long_summary" "$expected"
done
[[ "$(kv "$LONG_DIR/report-summary.txt" final_frame_sha256)" == "$(python3 - "$LONG_DIR/long-session-report.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
if r["deterministic_replay_sha256"] != r["final_frame_sha256"] or r["gate_passed"] is not True:
    raise SystemExit("long-session replay/report gate mismatch")
print(r["final_frame_sha256"])
PY
)" ]] || fail "long-session report/summary digest mismatch"

for expected in frontend_source_during_outage=null worker_launches_before_retry=2 \
  worker_launches_after_retry=3 unavailable_overlay_with_null_source=PASS \
  outage_photo_switch_rejected=PASS same_index_recovery_select_contract=PASS \
  broken_photo_misclassification_absent=PASS recovered_overlay_absent=PASS \
  recovered_frame_published=PASS; do
  require_line "$ui_initial_summary" "$expected"
done
for expected in worker_launches_before_retry=2 worker_launches_after_retry=3 \
  unavailable_overlay_visual=PASS alert_accessibility_contract=PASS retry_label_contract=PASS \
  retry_pointer_click=PASS recovered_overlay_absent=PASS recovered_frame_published=PASS; do
  require_line "$ui_existing_summary" "$expected"
done

head_commit="$(git rev-parse HEAD)"
ui_initial_worker_sha="$(kv "$ui_initial_summary" debug_worker_sha256)"
ui_existing_worker_sha="$(kv "$ui_existing_summary" debug_worker_sha256)"
ui_initial_app_sha="$(kv "$ui_initial_summary" debug_app_sha256)"
ui_existing_app_sha="$(kv "$ui_existing_summary" debug_app_sha256)"
[[ "$(kv "$ui_initial_summary" head_commit)" == "$head_commit" ]] || fail "initial-source UI evidence is from another commit"
[[ "$(kv "$ui_existing_summary" head_commit)" == "$head_commit" ]] || fail "existing-source UI evidence is from another commit"
[[ "$ui_initial_worker_sha" == "$ui_existing_worker_sha" ]] || fail "UI worker identities differ"
[[ "$ui_initial_app_sha" == "$ui_existing_app_sha" ]] || fail "UI app identities differ"
[[ "$ui_initial_worker_sha" == "$(sha256sum "$debug_worker" | awk '{print $1}')" ]] || fail "UI evidence does not bind the live protocol worker"
[[ "$ui_initial_app_sha" == "$(sha256sum "$debug_app" | awk '{print $1}')" ]] || fail "UI evidence does not bind the current debug app"

[[ "$(kv "$protocol_manifest" worker_binary_sha256)" == "$(sha256sum "$debug_worker" | awk '{print $1}')" ]] || fail "live protocol worker mismatch"
[[ "$(kv "$protocol_manifest" client_binary_sha256)" == "$(sha256sum "$protocol_client" | awk '{print $1}')" ]] || fail "live protocol client mismatch"
[[ "$(kv "$protocol_manifest" aot_build_manifest_sha256)" == "$aot_manifest_sha" ]] || fail "live protocol AOT manifest mismatch"
[[ "$(kv "$protocol_manifest" report_sha256)" == "$(sha256sum "$protocol_report" | awk '{print $1}')" ]] || fail "live protocol report mismatch"
require_line "$protocol_manifest" evidence_directory_mode=0700
require_line "$protocol_manifest" evidence_file_mode=0600

for backend in cuda opencl cpu; do
  release_backend_worker="$RELEASE_DIR/backend-workers/pm-halide-worker-$backend"
  require_file "$release_backend_worker"
  if ldd "$release_backend_worker" | grep -E 'libHalide|LLVM|wgpu|pollster|vulkan' >/dev/null; then
    fail "release $backend worker dynamically links a forbidden library"
  fi
  if nm -an "$release_backend_worker" | grep -E 'LLVMInitialize|halide_compile|wgpu|pollster' >/dev/null; then
    fail "release $backend worker contains forbidden compiler/JIT/wgpu symbols"
  fi
done
if ldd "$release_app" | grep -E 'libHalide|LLVM|wgpu|pollster' >/dev/null; then
  fail "release app dynamically links a forbidden library"
fi
nm -an "$RELEASE_DIR/backend-workers/pm-halide-worker-cuda" | grep halide_cuda_run >/dev/null \
  || fail "release CUDA worker lacks halide_cuda_run"
nm -an "$RELEASE_DIR/backend-workers/pm-halide-worker-opencl" | grep halide_opencl_run >/dev/null \
  || fail "release OpenCL worker lacks halide_opencl_run"
if nm -an "$RELEASE_DIR/backend-workers/pm-halide-worker-cpu" | grep -E 'halide_(cuda|opencl)_run' >/dev/null; then
  fail "release CPU worker unexpectedly contains a GPU runtime"
fi
if rg -n '(^|[^[:alnum:]_-])(wgpu|wgpu-hal|pollster)([^[:alnum:]_-]|$)' \
  src-tauri/Cargo.toml src-tauri/Cargo.lock src-tauri/*/Cargo.toml >/dev/null; then
  fail "retired renderer dependency remains in Cargo manifests/lock"
fi
[[ -z "$(git ls-files '*.wgsl')" ]] || fail "tracked WGSL files remain"

if rg -n -i '\.(arw|raw|cr2|cr3|nef|dng)([^[:alnum:]_]|$)|pixelmaster-u4-sony-corpus' \
  "$release_summary" "$sony_summary" "$long_summary" "$ui_initial_summary" \
  "$ui_existing_summary" "$protocol_summary" "$protocol_manifest" "$REVIEW_FILE" >/dev/null; then
  fail "private RAW identity leaked into primary final evidence"
fi

[[ -z "$(git status --porcelain --untracked-files=all)" ]] || fail "canonical Git worktree is not clean"
[[ -z "$(git diff --cached --name-only)" ]] || fail "staged files remain"
if [[ -n "$(git branch -r --contains "$head_commit")" ]]; then
  fail "HEAD already appears on a known remote branch"
fi

shopt -s nullglob
projects=("$PM_BUILD_TMP"/*.pmp "$PM_BUILD_TMP"/*/*.pmp /tmp/*.pmp /tmp/*/*.pmp)
((${#projects[@]} == 0)) || fail "temporary .pmp projects remain"
for proc in /proc/[0-9]*; do
  exe="$(readlink "$proc/exe" 2>/dev/null || true)"
  case "$exe" in
    /memfd:pm-halide-worker-*|*/pixelmaster|*/pm-halide-worker|*/pm-halide-worker-cuda|*/pm-halide-worker-opencl|*/pm-halide-worker-cpu|*/pm-u8-ui-worker-wrapper) fail "product process remains: $proc $exe" ;;
  esac
done

rm -rf "$OUTPUT_DIR"
install -d -m 700 "$OUTPUT_DIR"
summary_tmp="$OUTPUT_DIR/gate-summary.txt.tmp"
{
  printf 'schema_version=1\n'
  printf 'head_commit=%s\n' "$head_commit"
  printf 'release_worker_sha256=%s\n' "$release_worker_sha"
  printf 'release_opencl_worker_sha256=%s\n' "$release_opencl_worker_sha"
  printf 'release_cpu_worker_sha256=%s\n' "$release_cpu_worker_sha"
  printf 'release_tonecheck_sha256=%s\n' "$release_tonecheck_sha"
  printf 'release_app_sha256=%s\n' "$release_app_sha"
  printf 'release_bundle_sha256=%s\n' "$release_bundle_sha"
  printf 'aot_manifest_sha256=%s\n' "$aot_manifest_sha"
  printf 'release_summary_sha256=%s\n' "$(sha256sum "$release_summary" | awk '{print $1}')"
  printf 'sony_summary_sha256=%s\n' "$(sha256sum "$sony_summary" | awk '{print $1}')"
  printf 'long_session_summary_sha256=%s\n' "$(sha256sum "$long_summary" | awk '{print $1}')"
  printf 'ui_initial_summary_sha256=%s\n' "$(sha256sum "$ui_initial_summary" | awk '{print $1}')"
  printf 'ui_existing_summary_sha256=%s\n' "$(sha256sum "$ui_existing_summary" | awk '{print $1}')"
  printf 'protocol_summary_sha256=%s\n' "$(sha256sum "$protocol_summary" | awk '{print $1}')"
  printf 'review_sha256=%s\n' "$(sha256sum "$REVIEW_FILE" | awk '{print $1}')"
  printf 'FINAL_VERIFICATION_PASS\n'
} >"$summary_tmp"
chmod 600 "$summary_tmp"
mv "$summary_tmp" "$OUTPUT_DIR/gate-summary.txt"
printf 'PixelMaster U8 final verification passed (%s)\n' "$OUTPUT_DIR"
