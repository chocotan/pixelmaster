#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset PM_HALIDE_DEV_AOT_DIR
EVIDENCE_DIR="${PM_HALIDE_U2_EVIDENCE_DIR:-/tmp/pixelmaster-halide-u2}"
AOT_BUILD_DIR="${PM_HALIDE_AOT_BUILD_DIR:?PM_HALIDE_AOT_BUILD_DIR is required for the final feature-on protocol gate}"
HALIDE_ROOT="${PM_HALIDE_ROOT:?PM_HALIDE_ROOT is required for the final feature-on protocol gate}"
CARGO_MANIFEST="$ROOT/src-tauri/Cargo.toml"
TARGET_DIR="$ROOT/src-tauri/target/debug"

umask 077
case "$EVIDENCE_DIR" in
  /tmp/*) ;;
  *) printf 'PM_HALIDE_U2_EVIDENCE_DIR must stay under /tmp\n' >&2; exit 1 ;;
esac
case "$AOT_BUILD_DIR" in
  /tmp/*) ;;
  *) printf 'PM_HALIDE_AOT_BUILD_DIR must stay under /tmp\n' >&2; exit 1 ;;
esac
case "$HALIDE_ROOT" in
  /tmp/*) ;;
  *) printf 'PM_HALIDE_ROOT must stay under /tmp\n' >&2; exit 1 ;;
esac
if [[ ! -d "$HALIDE_ROOT" || -L "$HALIDE_ROOT" ]]; then
  printf 'PM_HALIDE_ROOT must be a real preserved directory: %s\n' "$HALIDE_ROOT" >&2
  exit 1
fi
HALIDE_ROOT="$(realpath -e "$HALIDE_ROOT")"
if [[ ! -x "$HALIDE_ROOT/bin/gengen" || ! -f "$HALIDE_ROOT/lib/libHalide.so.21.0.0" ]]; then
  printf 'PM_HALIDE_ROOT is missing the verified Halide 21 toolchain\n' >&2
  exit 1
fi
if [[ ! -d "$AOT_BUILD_DIR" || -L "$AOT_BUILD_DIR" ]]; then
  printf 'PM_HALIDE_AOT_BUILD_DIR must be a real preserved directory: %s\n' "$AOT_BUILD_DIR" >&2
  exit 1
fi
AOT_BUILD_DIR="$(realpath -e "$AOT_BUILD_DIR")"
if [[ ! -f "$AOT_BUILD_DIR/aot-build-manifest.txt" || ! -f "$AOT_BUILD_DIR/cmake/libpm_halide_u1.a" ]]; then
  printf 'PM_HALIDE_AOT_BUILD_DIR is missing the deterministic manifest or linked archive\n' >&2
  exit 1
fi
if [[ -L "$EVIDENCE_DIR" ]]; then
  printf 'refusing symlinked evidence directory: %s\n' "$EVIDENCE_DIR" >&2
  exit 1
fi
install -d -m 700 "$EVIDENCE_DIR"
rm -f \
  "$EVIDENCE_DIR/contract-tests.log" \
  "$EVIDENCE_DIR/process-build.log" \
  "$EVIDENCE_DIR/gate-summary.txt" \
  "$EVIDENCE_DIR/gate-summary.txt.tmp" \
  "$EVIDENCE_DIR/evidence-manifest.txt" \
  "$EVIDENCE_DIR/evidence-manifest.txt.tmp" \
  "$EVIDENCE_DIR/report.json" \
  "$EVIDENCE_DIR/test-inventory.txt" \
  "$EVIDENCE_DIR/worker-aot-identity.json"
TEST_LOG="$(mktemp /tmp/pixelmaster-halide-u2-tests.XXXXXX)"
BUILD_LOG="$(mktemp /tmp/pixelmaster-halide-u2-build.XXXXXX)"
trap 'rm -f "$TEST_LOG" "$BUILD_LOG"' EXIT

if ! cargo test --manifest-path "$CARGO_MANIFEST" \
  -p pm-render-contract \
  >"$TEST_LOG" 2>&1; then
  tail -100 "$TEST_LOG" >&2
  exit 1
fi
if ! PM_HALIDE_AOT_BUILD_DIR="$AOT_BUILD_DIR" cargo test --manifest-path "$CARGO_MANIFEST" \
  -p pm-halide-worker --features halide-aot \
  -- --test-threads=1 \
  >>"$TEST_LOG" 2>&1; then
  tail -100 "$TEST_LOG" >&2
  exit 1
fi
if ! cargo test --manifest-path "$CARGO_MANIFEST" \
  -p pm-engine --lib \
  >>"$TEST_LOG" 2>&1; then
  tail -100 "$TEST_LOG" >&2
  exit 1
fi
if ! cargo build --manifest-path "$CARGO_MANIFEST" \
  -p pm-engine --bin halideprotocol \
  >"$BUILD_LOG" 2>&1; then
  tail -100 "$BUILD_LOG" >&2
  exit 1
fi
if ! PM_HALIDE_AOT_BUILD_DIR="$AOT_BUILD_DIR" cargo build --manifest-path "$CARGO_MANIFEST" \
  -p pm-halide-worker --features halide-aot --bin pm-halide-worker \
  >>"$BUILD_LOG" 2>&1; then
  tail -100 "$BUILD_LOG" >&2
  exit 1
fi

worker_identity="$($TARGET_DIR/pm-halide-worker aot-build-identity)"
aot_manifest_digest="$(sha256sum "$AOT_BUILD_DIR/aot-build-manifest.txt" | awk '{print $1}')"
linked_archive_digest="$(sha256sum "$AOT_BUILD_DIR/cmake/libpm_halide_u1.a" | awk '{print $1}')"
jq -e --arg manifest "$aot_manifest_digest" --arg archive "$linked_archive_digest" '
  .schema_version == 3 and
  .backend == "cuda" and
  .target_request == "host-cuda-cuda_capability_86" and
  .deterministic_manifest_sha256 == $manifest and
  .artifacts.linked_archive_sha256 == $archive
' <<<"$worker_identity" >/dev/null
sed "s|$ROOT|<WORKTREE>|g" <<<"$worker_identity" >"$EVIDENCE_DIR/worker-aot-identity.json"

sed "s|$ROOT|<WORKTREE>|g" "$TEST_LOG" >"$EVIDENCE_DIR/contract-tests.log"
sed "s|$ROOT|<WORKTREE>|g" "$BUILD_LOG" >"$EVIDENCE_DIR/process-build.log"

report="$($TARGET_DIR/halideprotocol "$TARGET_DIR/pm-halide-worker")"
printf '%s\n' "$report" >"$EVIDENCE_DIR/report.json"

grep '^test .* \.\.\. ok$' "$TEST_LOG" \
  | sed -e 's/^test //' -e 's/ \.\.\. ok$//' \
  | sort -u \
  >"$EVIDENCE_DIR/test-inventory.txt"
if [[ ! -s "$EVIDENCE_DIR/test-inventory.txt" ]]; then
  printf 'failed to extract the U2 test inventory\n' >&2
  exit 1
fi
source_digest="$(
  sha256sum \
    "$ROOT/src-tauri/pm-render-contract/src/lib.rs" \
    "$ROOT/src-tauri/pm-render-contract/src/error.rs" \
    "$ROOT/src-tauri/pm-render-contract/src/lifecycle.rs" \
    "$ROOT/src-tauri/pm-render-contract/src/mapping.rs" \
    "$ROOT/src-tauri/pm-render-contract/src/protocol.rs" \
    "$ROOT/src-tauri/pm-render-contract/tests/protocol_contract.rs" \
    "$ROOT/src-tauri/pm-render-contract/Cargo.toml" \
    "$ROOT/src-tauri/pm-halide-worker/src/lib.rs" \
    "$ROOT/src-tauri/pm-halide-worker/src/main.rs" \
    "$ROOT/src-tauri/pm-halide-worker/src/runtime.rs" \
    "$ROOT/src-tauri/pm-halide-worker/src/service.rs" \
    "$ROOT/src-tauri/pm-halide-worker/tests/worker_smoke.rs" \
    "$ROOT/src-tauri/pm-halide-worker/build.rs" \
    "$ROOT/src-tauri/pm-halide-worker/Cargo.toml" \
    "$ROOT/src-tauri/engine/src/halide_client.rs" \
    "$ROOT/src-tauri/engine/src/halide_engine.rs" \
    "$ROOT/src-tauri/engine/src/lib.rs" \
    "$ROOT/src-tauri/engine/src/bin/halideprotocol.rs" \
    "$ROOT/src-tauri/engine/Cargo.toml" \
    "$ROOT/src-tauri/Cargo.toml" \
    "$ROOT/src-tauri/Cargo.lock" \
    "$ROOT/package.json" \
    "$ROOT/pnpm-lock.yaml" \
    "$ROOT/scripts/verify-halide-protocol.sh" \
    | awk '{print $1}' \
    | sha256sum \
    | awk '{print $1}'
)"
aot_identity_digest="$(sha256sum "$EVIDENCE_DIR/worker-aot-identity.json" | awk '{print $1}')"
worker_digest="$(sha256sum "$TARGET_DIR/pm-halide-worker" | awk '{print $1}')"
client_digest="$(sha256sum "$TARGET_DIR/halideprotocol" | awk '{print $1}')"
report_digest="$(sha256sum "$EVIDENCE_DIR/report.json" | awk '{print $1}')"
test_count="$(wc -l <"$EVIDENCE_DIR/test-inventory.txt")"
manifest_tmp="$EVIDENCE_DIR/evidence-manifest.txt.tmp"
printf '%s\n' \
  "aot_build_manifest_sha256=$aot_manifest_digest" \
  "aot_identity_sha256=$aot_identity_digest" \
  'aot_worker_feature=halide-aot' \
  "cargo_version=$(cargo --version)" \
  "client_binary_sha256=$client_digest" \
  'evidence_directory_mode=0700' \
  'evidence_file_mode=0600' \
  "head_commit=$(git -C "$ROOT" rev-parse HEAD)" \
  "linked_archive_sha256=$linked_archive_digest" \
  "protocol_source_set_sha256=$source_digest" \
  "report_sha256=$report_digest" \
  "rustc_version=$(rustc --version)" \
  "test_count=$test_count" \
  "worker_binary_sha256=$worker_digest" \
  >"$manifest_tmp"

grep -q '"aot_render":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"automatic_restart":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"deadline_classification":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"explicit_retry":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"export_contract":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"graceful_shutdown":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"initial_source_retry":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"live_terminal_kill":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"protocol":"sock-seqpacket-scm-rights-sealed-memfd"' "$EVIDENCE_DIR/report.json"
grep -q '"render_rejection_state":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"restart_failure_terminal":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"sidecar_replay":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"stale_source_rejection":"passed"' "$EVIDENCE_DIR/report.json"
grep -q '"state":"ready"' "$EVIDENCE_DIR/report.json"
grep -q '"transactional_source_replacement":"passed"' "$EVIDENCE_DIR/report.json"

find "$EVIDENCE_DIR" -type f -exec chmod 600 {} +
if rg -n '/home/|Downloads|\.ARW|\.rgbf32' "$EVIDENCE_DIR" >/dev/null; then
  rm -f "$manifest_tmp"
  printf 'private path or RAW artifact leaked into U2 evidence\n' >&2
  exit 1
fi
summary_tmp="$EVIDENCE_DIR/gate-summary.txt.tmp"
printf '%s\n' \
  'aot-worker-tests=passed' \
  'aot-process-render=passed' \
  'contract-tests=passed' \
  'process-build=passed' \
  'fault-smoke=passed' \
  >"$summary_tmp"
chmod 600 "$manifest_tmp" "$summary_tmp"
mv -f "$manifest_tmp" "$EVIDENCE_DIR/evidence-manifest.txt"
mv -f "$summary_tmp" "$EVIDENCE_DIR/gate-summary.txt"
printf 'Halide final protocol gate passed. Evidence: %s\n' "$EVIDENCE_DIR"
