#!/usr/bin/env bash
# Build the debug AOT worker and custom-protocol app once, then run the two
# DISPLAY-sharing U8 renderer lifecycle gates strictly serially.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
unset PM_HALIDE_DEV_AOT_DIR

HALIDE_ROOT="${PM_HALIDE_ROOT:?PM_HALIDE_ROOT is required}"
AOT_BUILD_DIR="${PM_HALIDE_AOT_BUILD_DIR:?PM_HALIDE_AOT_BUILD_DIR is required}"
DISPLAY_VALUE="${PM_U8_UI_DISPLAY:-:0}"
BUILD_EVIDENCE="${PM_HALIDE_U8_UI_BUILD_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/ui-build}"
INITIAL_EVIDENCE="${PM_HALIDE_U8_UI_INITIAL_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/ui-initial-source}"
EXISTING_EVIDENCE="${PM_HALIDE_U8_UI_EXISTING_EVIDENCE_DIR:-$PM_BUILD_ROOT/evidence/ui-lifecycle}"

for entry in \
  "PM_HALIDE_ROOT:$HALIDE_ROOT" \
  "PM_HALIDE_AOT_BUILD_DIR:$AOT_BUILD_DIR" \
  "PM_HALIDE_U8_UI_BUILD_EVIDENCE_DIR:$BUILD_EVIDENCE" \
  "PM_HALIDE_U8_UI_INITIAL_EVIDENCE_DIR:$INITIAL_EVIDENCE" \
  "PM_HALIDE_U8_UI_EXISTING_EVIDENCE_DIR:$EXISTING_EVIDENCE"; do
  name="${entry%%:*}"
  value="${entry#*:}"
  case "$name" in
    PM_HALIDE_ROOT|PM_HALIDE_AOT_BUILD_DIR)
      pm_require_build_path "$name" "$value" >/dev/null
      ;;
    *)
      pm_require_mutable_build_path "$name" "$value" >/dev/null
      ;;
  esac
done
[[ -d "$HALIDE_ROOT" ]] || { printf 'invalid Halide root: %s\n' "$HALIDE_ROOT" >&2; exit 1; }
[[ -f "$AOT_BUILD_DIR/aot-build-manifest.txt" ]] || { printf 'invalid AOT build directory: %s\n' "$AOT_BUILD_DIR" >&2; exit 1; }
for command in cargo cc jq magick import wmctrl xwininfo rg flock sha256sum; do
  command -v "$command" >/dev/null || { printf 'missing U8 UI dependency: %s\n' "$command" >&2; exit 1; }
done
for proc in /proc/[0-9]*; do
  exe="$(readlink "$proc/exe" 2>/dev/null || true)"
  case "${exe##*/}" in
    pixelmaster|pm-halide-worker|pm-u8-ui-worker-wrapper)
      printf 'U8 UI gate requires no existing product process: %s %s\n' "$proc" "$exe" >&2
      exit 1
      ;;
  esac
done

rm -rf "$BUILD_EVIDENCE"
install -d -m 700 "$BUILD_EVIDENCE"
export PM_HALIDE_ROOT="$(realpath -e "$HALIDE_ROOT")"
export PM_HALIDE_AOT_BUILD_DIR="$(realpath -e "$AOT_BUILD_DIR")"
if [[ -n "${PM_HALIDE_SOURCE_ROOT:-}" ]]; then
  export PM_HALIDE_SOURCE_ROOT
fi

if ! cargo build --manifest-path src-tauri/Cargo.toml \
  -p pm-halide-worker --features halide-aot --bin pm-halide-worker \
  >"$BUILD_EVIDENCE/worker-build.log" 2>&1; then
  tail -100 "$BUILD_EVIDENCE/worker-build.log" >&2
  exit 1
fi
if ! cargo build --manifest-path src-tauri/Cargo.toml \
  -p pixelmaster --features custom-protocol \
  >"$BUILD_EVIDENCE/app-build.log" 2>&1; then
  tail -100 "$BUILD_EVIDENCE/app-build.log" >&2
  exit 1
fi
find "$BUILD_EVIDENCE" -type f -exec chmod 600 {} +

worker="$repo_root/src-tauri/target/debug/pm-halide-worker"
app="$repo_root/src-tauri/target/debug/pixelmaster"
[[ -x "$worker" && -x "$app" ]] || { printf 'U8 UI debug binaries are missing\n' >&2; exit 1; }

PM_U8_UI_REPO="$repo_root" \
PM_U8_UI_DISPLAY="$DISPLAY_VALUE" \
PM_U8_UI_EVIDENCE_DIR="$INITIAL_EVIDENCE" \
  scripts/verify-halide-ui-initial-source.sh
PM_U8_UI_REPO="$repo_root" \
PM_U8_UI_DISPLAY="$DISPLAY_VALUE" \
PM_U8_UI_EVIDENCE_DIR="$EXISTING_EVIDENCE" \
  scripts/verify-halide-ui-lifecycle.sh

head_commit="$(git rev-parse HEAD)"
worker_sha="$(sha256sum "$worker" | awk '{print $1}')"
app_sha="$(sha256sum "$app" | awk '{print $1}')"
for summary in "$INITIAL_EVIDENCE/gate-summary.txt" "$EXISTING_EVIDENCE/gate-summary.txt"; do
  grep -Fxq "head_commit=$head_commit" "$summary"
  grep -Fxq "debug_worker_sha256=$worker_sha" "$summary"
  grep -Fxq "debug_app_sha256=$app_sha" "$summary"
done
{
  printf 'schema_version=1\n'
  printf 'head_commit=%s\n' "$head_commit"
  printf 'debug_worker_sha256=%s\n' "$worker_sha"
  printf 'debug_app_sha256=%s\n' "$app_sha"
  printf 'initial_summary_sha256=%s\n' "$(sha256sum "$INITIAL_EVIDENCE/gate-summary.txt" | awk '{print $1}')"
  printf 'existing_summary_sha256=%s\n' "$(sha256sum "$EXISTING_EVIDENCE/gate-summary.txt" | awk '{print $1}')"
  printf 'U8_UI_GATES_PASS\n'
} >"$BUILD_EVIDENCE/gate-summary.txt"
chmod 600 "$BUILD_EVIDENCE/gate-summary.txt"
printf 'PixelMaster U8 UI lifecycle gates passed serially (%s)\n' "$BUILD_EVIDENCE"
