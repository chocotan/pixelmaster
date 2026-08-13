#!/usr/bin/env bash
# U8 50-photo / 500-update Halide product long-session qualification.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
unset PM_HALIDE_DEV_AOT_DIR

EVIDENCE_DIR="${PM_HALIDE_U8_LONG_SESSION_EVIDENCE_DIR:-/tmp/pixelmaster-u8-long-session}"
EVIDENCE_DIR="$(realpath -m "$EVIDENCE_DIR")"
case "$EVIDENCE_DIR" in /tmp/*) ;; *)
  printf 'PM_HALIDE_U8_LONG_SESSION_EVIDENCE_DIR must resolve under /tmp\n' >&2
  exit 1
  ;;
esac
[[ ! -L "$EVIDENCE_DIR" ]] || {
  printf 'refusing symlinked evidence directory: %s\n' "$EVIDENCE_DIR" >&2
  exit 1
}
install -d -m 700 "$EVIDENCE_DIR"
rm -f \
  "$EVIDENCE_DIR/gate-summary.txt" \
  "$EVIDENCE_DIR/gate-summary.txt.tmp" \
  "$EVIDENCE_DIR/report-summary.txt" \
  "$EVIDENCE_DIR/long-session-report.json" \
  "$EVIDENCE_DIR/long-session-test.log"
: >"$EVIDENCE_DIR/gate.log"
chmod 600 "$EVIDENCE_DIR/gate.log"

HALIDE_ROOT="${PM_HALIDE_ROOT:-}"
AOT_BUILD_DIR="${PM_HALIDE_AOT_BUILD_DIR:-}"
WORKER="${PM_HALIDE_WORKER:-$repo_root/src-tauri/target/release/pm-halide-worker}"

case "$HALIDE_ROOT" in /tmp/*) ;; *)
  printf 'PM_HALIDE_ROOT must be set under /tmp\n' >&2
  exit 1
  ;;
esac
case "$AOT_BUILD_DIR" in /tmp/*) ;; *)
  printf 'PM_HALIDE_AOT_BUILD_DIR must stay under /tmp\n' >&2
  exit 1
  ;;
esac
case "$EVIDENCE_DIR" in /tmp/*) ;; *)
  printf 'PM_HALIDE_U8_LONG_SESSION_EVIDENCE_DIR must stay under /tmp\n' >&2
  exit 1
  ;;
esac

[[ -d "$HALIDE_ROOT" && ! -L "$HALIDE_ROOT" ]] || {
  printf 'invalid Halide root: %s\n' "$HALIDE_ROOT" >&2
  exit 1
}
[[ -d "$AOT_BUILD_DIR" && ! -L "$AOT_BUILD_DIR" ]] || {
  printf 'invalid AOT build directory: %s\n' "$AOT_BUILD_DIR" >&2
  exit 1
}
[[ -f "$AOT_BUILD_DIR/aot-build-manifest.txt" ]] || {
  printf 'AOT manifest missing: %s\n' "$AOT_BUILD_DIR" >&2
  exit 1
}
[[ -x "$WORKER" && ! -L "$WORKER" ]] || {
  printf 'release worker missing or symlinked: %s\n' "$WORKER" >&2
  exit 1
}

HALIDE_ROOT="$(realpath -e "$HALIDE_ROOT")"
AOT_BUILD_DIR="$(realpath -e "$AOT_BUILD_DIR")"
WORKER="$(realpath -e "$WORKER")"

log() {
  printf '%s\n' "$*" | tee -a "$EVIDENCE_DIR/gate.log" >/dev/null
  printf '%s\n' "$*"
}

fail() {
  printf 'FAIL: %s\n' "$*" | tee -a "$EVIDENCE_DIR/gate.log" >&2
  exit 1
}

worker_sha_before="$(sha256sum "$WORKER" | awk '{print $1}')"
manifest_sha="$(sha256sum "$AOT_BUILD_DIR/aot-build-manifest.txt" | awk '{print $1}')"
report="$EVIDENCE_DIR/long-session-report.json"
raw_log="$(mktemp /tmp/pixelmaster-u8-long-session-cargo.XXXXXX.log)"
sidecar_log="$(mktemp /tmp/pixelmaster-u8-sidecar-recovery-cargo.XXXXXX.log)"
chmod 600 "$raw_log" "$sidecar_log"
cleanup() {
  rm -f "$raw_log" "$sidecar_log"
}
trap cleanup EXIT
log_file="$EVIDENCE_DIR/long-session-test.log"
rm -f "$report"
log "[u8-long] worker_sha256=$worker_sha_before manifest_sha256=$manifest_sha"

export PM_HALIDE_ROOT="$HALIDE_ROOT"
export PM_HALIDE_AOT_BUILD_DIR="$AOT_BUILD_DIR"
export PM_HALIDE_WORKER="$WORKER"
export PM_HALIDE_RUN_LONG_SESSION=1
export PM_HALIDE_LONG_SESSION_REPORT="$report"
if [[ -n "${PM_HALIDE_SOURCE_ROOT:-}" ]]; then
  export PM_HALIDE_SOURCE_ROOT
fi

if ! cargo test --manifest-path src-tauri/Cargo.toml \
  -p pm-engine --release --test product_halide_long_session \
  product_halide_survives_fifty_photos_and_five_hundred_seeded_updates -- --exact --nocapture >"$raw_log" 2>&1; then
  tail -120 "$raw_log" >&2
  fail "long-session integration test failed"
fi
if ! grep -F 'test result: ok. 1 passed; 0 failed' "$raw_log" >/dev/null; then
  fail "long-session Cargo log lacks the exact one-test pass marker"
fi
debug_worker="$repo_root/src-tauri/target/debug/pm-halide-worker"
if ! cargo build --manifest-path src-tauri/Cargo.toml \
  -p pm-halide-worker --features halide-aot --bin pm-halide-worker >>"$sidecar_log" 2>&1; then
  tail -120 "$sidecar_log" >&2
  fail "feature-on debug worker build for sidecar recovery failed"
fi
if ! PM_HALIDE_WORKER="$debug_worker" PM_HALIDE_RUN_SIDECAR_RECOVERY=1 \
  cargo test --manifest-path src-tauri/Cargo.toml \
  -p pm-engine --test product_halide_long_session \
  rejected_sidecar_revision_does_not_poison_explicit_retry -- --exact --nocapture >"$sidecar_log" 2>&1; then
  tail -120 "$sidecar_log" >&2
  fail "focused sidecar recovery integration test failed"
fi
if ! grep -F 'test result: ok. 1 passed; 0 failed' "$sidecar_log" >/dev/null; then
  fail "sidecar recovery Cargo log lacks the exact one-test pass marker"
fi
{
  printf 'test_target=product_halide_long_session\n'
  printf 'test_result=1 passed; 0 failed\n'
  printf 'sidecar_recovery_result=1 passed; 0 failed\n'
  printf 'raw_log_retained=false\n'
} >"$log_file"
chmod 600 "$log_file"
[[ -f "$report" ]] || fail "long-session report was not published"
chmod 600 "$report"
worker_sha_after="$(sha256sum "$WORKER" | awk '{print $1}')"
[[ "$worker_sha_before" == "$worker_sha_after" ]] || fail "release worker changed during long-session qualification"

python3 - "$report" "$EVIDENCE_DIR/report-summary.txt" <<'PY'
import json, pathlib, sys
report_path = pathlib.Path(sys.argv[1])
summary_path = pathlib.Path(sys.argv[2])
r = json.loads(report_path.read_text())
required = {
    "schema_version", "initial_source_recovery_passed", "photo_count", "update_count", "render_count",
    "deterministic_replay_count", "source_identity_count", "final_source_id",
    "final_source_revision", "final_generation", "final_params_revision",
    "worker_pid_count", "worker_restart_count", "initial_worker",
    "maximum_sampled_worker", "final_worker", "initial_parent", "maximum_sampled_parent",
    "final_parent", "maximum_sampled_worker_rss_growth_bytes",
    "final_worker_rss_growth_bytes", "maximum_sampled_worker_fd_growth",
    "final_worker_fd_growth", "maximum_sampled_parent_rss_growth_bytes",
    "maximum_sampled_parent_fd_growth", "final_parent_fd_growth",
    "distinct_final_frame_sha256_count", "final_frame_sha256",
    "deterministic_replay_sha256", "elapsed_ms", "gate_passed",
}
if set(r) != required:
    raise SystemExit(f"report fields differ: missing={sorted(required-set(r))} unknown={sorted(set(r)-required)}")
checks = [
    (r["schema_version"] == 1, "schema_version"),
    (r["initial_source_recovery_passed"] is True, "initial source recovery"),
    (r["photo_count"] == 50, "photo_count"),
    (r["update_count"] == 500, "update_count"),
    (r["render_count"] == 501, "render_count"),
    (r["deterministic_replay_count"] == 1, "deterministic_replay_count"),
    (r["source_identity_count"] == 50, "source_identity_count"),
    (r["final_source_id"] == 50 and r["final_source_revision"] == 1, "final source identity"),
    (r["worker_pid_count"] == 1, "worker_pid_count"),
    (r["worker_restart_count"] == 0, "worker_restart_count"),
    (r["maximum_sampled_worker_rss_growth_bytes"] <= 256 * 1024 * 1024, "maximum sampled worker RSS growth"),
    (r["final_worker_rss_growth_bytes"] <= 64 * 1024 * 1024, "final worker RSS growth"),
    (r["maximum_sampled_worker_fd_growth"] <= 64, "maximum sampled worker FD growth"),
    (r["final_worker_fd_growth"] <= 16, "final worker FD growth"),
    (r["maximum_sampled_parent_rss_growth_bytes"] <= 128 * 1024 * 1024, "maximum sampled parent RSS growth"),
    (r["maximum_sampled_parent_fd_growth"] <= 64, "maximum sampled parent FD growth"),
    (r["final_parent_fd_growth"] <= 16, "final parent FD growth"),
    (r["distinct_final_frame_sha256_count"] == 50, "distinct final frames"),
    (len(r["final_frame_sha256"]) == 64, "final frame digest"),
    (r["deterministic_replay_sha256"] == r["final_frame_sha256"], "deterministic replay"),
    (r["elapsed_ms"] > 0, "elapsed_ms"),
    (r["gate_passed"] is True, "gate_passed"),
]
failed = [name for passed, name in checks if not passed]
if failed:
    raise SystemExit("long-session report failed: " + ", ".join(failed))
lines = [
    "U8_LONG_SESSION_REPORT_PASS",
    f"initial_source_recovery_passed={r['initial_source_recovery_passed']}",
    f"photo_count={r['photo_count']}",
    f"update_count={r['update_count']}",
    f"render_count={r['render_count']}",
    f"source_identity_count={r['source_identity_count']}",
    f"worker_pid_count={r['worker_pid_count']}",
    f"worker_restart_count={r['worker_restart_count']}",
    f"maximum_sampled_worker_rss_growth_bytes={r['maximum_sampled_worker_rss_growth_bytes']}",
    f"final_worker_rss_growth_bytes={r['final_worker_rss_growth_bytes']}",
    f"maximum_sampled_worker_fd_growth={r['maximum_sampled_worker_fd_growth']}",
    f"final_worker_fd_growth={r['final_worker_fd_growth']}",
    f"maximum_sampled_parent_rss_growth_bytes={r['maximum_sampled_parent_rss_growth_bytes']}",
    f"maximum_sampled_parent_fd_growth={r['maximum_sampled_parent_fd_growth']}",
    f"final_parent_fd_growth={r['final_parent_fd_growth']}",
    f"distinct_final_frame_sha256_count={r['distinct_final_frame_sha256_count']}",
    f"final_frame_sha256={r['final_frame_sha256']}",
    f"elapsed_ms={r['elapsed_ms']}",
]
summary_path.write_text("\n".join(lines) + "\n")
print(" ".join(lines[1:]))
PY
chmod 600 "$EVIDENCE_DIR/report-summary.txt"

if ! grep -F 'test_result=1 passed; 0 failed' "$log_file" >/dev/null; then
  fail "sanitized long-session test marker is missing"
fi
if grep -RIE '/home/|\.ARW|\.arw|PM_RAW_CORPUS' "$EVIDENCE_DIR" >/dev/null; then
  fail "private path or RAW filename leaked into long-session evidence"
fi
if find "$EVIDENCE_DIR" -type d ! -perm 0700 -print -quit | grep . >/dev/null; then
  fail "long-session evidence contains a directory without mode 0700"
fi
if find "$EVIDENCE_DIR" -type f ! -perm 0600 -print -quit | grep . >/dev/null; then
  fail "long-session evidence contains a file without mode 0600"
fi

summary_tmp="$EVIDENCE_DIR/gate-summary.txt.tmp"
{
  printf 'head_commit=%s\n' "$(git rev-parse HEAD)"
  printf 'worker_sha256=%s\n' "$worker_sha_after"
  printf 'aot_manifest_sha256=%s\n' "$manifest_sha"
  printf 'sidecar_recovery_passed=True\n'
  cat "$EVIDENCE_DIR/report-summary.txt"
  printf 'U8_LONG_SESSION_PASS\n'
} >"$summary_tmp"
chmod 600 "$summary_tmp"
mv -f "$summary_tmp" "$EVIDENCE_DIR/gate-summary.txt"
log "[u8-long] all 50-photo/500-update gates passed"
printf '%s\n' "Halide U8 long-session gate passed ($EVIDENCE_DIR)"
