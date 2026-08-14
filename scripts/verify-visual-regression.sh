#!/usr/bin/env bash
set -euo pipefail
umask 077

run_dir=""
print_artifact_dir() {
  local status=$?
  trap - EXIT
  if [[ -n "$run_dir" && -d "$run_dir" ]]; then
    find "$run_dir" -type d -exec chmod 700 {} + 2>/dev/null || true
    find "$run_dir" -type f -exec chmod 600 {} + 2>/dev/null || true
    printf 'VISUAL_ARTIFACT_DIR=%s\n' "$run_dir"
  fi
  exit "$status"
}
trap print_artifact_dir EXIT

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

mode="${1:-compare}"
case "$mode" in
  compare) ;;
  approve)
    : "${PM_VISUAL_APPROVAL_REASON:?PM_VISUAL_APPROVAL_REASON is required for baseline approval}"
    ;;
  reapprove)
    : "${PM_VISUAL_APPROVAL_REASON:?PM_VISUAL_APPROVAL_REASON is required for baseline reapproval}"
    [[ "${PM_VISUAL_REBIND:-}" == "1" ]] || {
      printf 'reapproval requires PM_VISUAL_REBIND=1\n' >&2
      exit 2
    }
    ;;
  *) printf 'usage: %s [compare|approve|reapprove]\n' "$0" >&2; exit 2 ;;
esac

: "${PM_HALIDE_WORKER:?PM_HALIDE_WORKER must name a provenance-qualified sealed worker}"
: "${PM_HALIDE_CANONICAL_AOT_DIR:?PM_HALIDE_CANONICAL_AOT_DIR must name its canonical AOT authority}"

[[ -f "$PM_HALIDE_WORKER" && -x "$PM_HALIDE_WORKER" ]] || {
  printf 'PM_HALIDE_WORKER is not an executable file: %s\n' "$PM_HALIDE_WORKER" >&2
  exit 2
}
[[ -d "$PM_HALIDE_CANONICAL_AOT_DIR" ]] || {
  printf 'PM_HALIDE_CANONICAL_AOT_DIR is not a directory: %s\n' "$PM_HALIDE_CANONICAL_AOT_DIR" >&2
  exit 2
}
command -v jq >/dev/null 2>&1 || {
  printf 'jq is required to validate render-session.json\n' >&2
  exit 2
}

suite="${PM_VISUAL_SUITE:-tone-core-v1}"
backend="${PM_VISUAL_BACKEND:-cuda}"
[[ "$suite" =~ ^[a-z0-9]+(-[a-z0-9]+)*$ ]] || {
  printf 'PM_VISUAL_SUITE must be a lowercase identifier\n' >&2
  exit 2
}
[[ "$backend" =~ ^[a-z0-9]+(-[a-z0-9]+)*$ ]] || {
  printf 'PM_VISUAL_BACKEND must be a lowercase identifier\n' >&2
  exit 2
}

manifest="$repo_root/tests/visual/$suite.toml"
raw="${PM_VISUAL_RAW:-$repo_root/example-arw/DSC08947.ARW}"
baseline_root="${PM_VISUAL_BASELINE_DIR:-$repo_root/tests/visual-baselines}"
artifact_root="${PM_VISUAL_ARTIFACT_DIR:-$repo_root/tests/visual-artifacts}"

[[ -f "$manifest" ]] || { printf 'visual suite is missing: %s\n' "$manifest" >&2; exit 2; }
[[ -f "$raw" ]] || { printf 'visual RAW is missing: %s\n' "$raw" >&2; exit 2; }

require_ignored_if_repo_local() {
  local path="$1"
  local canonical relative
  canonical="$(realpath -m "$path")"
  if [[ "$canonical" == "$repo_root" || "$canonical" == "$repo_root/"* ]]; then
    relative="${canonical#"$repo_root"/}"
    if [[ -z "$relative" ]] || ! git check-ignore -q -- "$relative/.visual-private-probe"; then
      printf 'repo-local visual path must be gitignored: %s\n' "$canonical" >&2
      exit 2
    fi
  fi
}

require_ignored_if_repo_local "$baseline_root"
require_ignored_if_repo_local "$artifact_root"
install -d -m 700 "$baseline_root" "$artifact_root"

baseline_dir="$baseline_root/$suite/$backend"
if [[ "$mode" == "compare" && ! -f "$baseline_dir/baseline-manifest.json" ]]; then
  printf 'approved visual baseline is missing; run pnpm visual:approve first\n' >&2
  exit 2
fi
run_dir="$(mktemp -d "$artifact_root/run-${suite}-${backend}.XXXXXX")"
actual_dir="$run_dir/render"
report_dir="$run_dir/report"
install -d -m 700 "$actual_dir"

export PM_HALIDE_WORKER PM_HALIDE_CANONICAL_AOT_DIR
export PM_VISUAL_BACKEND="$backend"
export PM_TONECHECK_SAVE_FRAMES=1

cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin tonecheck -- \
  --preset-manifest "$manifest" "$raw" "$actual_dir"

find "$run_dir" -type d -exec chmod 700 {} +
find "$run_dir" -type f -exec chmod 600 {} +
[[ -f "$actual_dir/render-session.json" ]] || {
  printf 'tonecheck did not publish render-session.json\n' >&2
  exit 1
}
frame_count="$(jq -er '
  if (.frames | type) != "object" or (.frames | length) == 0 then
    error("render session contains no structured frames")
  else
    (.frames | length)
  end
' "$actual_dir/render-session.json")"
[[ "$frame_count" =~ ^[1-9][0-9]*$ ]] || {
  printf 'tonecheck render-session frame count is invalid\n' >&2
  exit 1
}

common=(
  --manifest "$manifest"
  --actual-dir "$actual_dir"
  --baseline-dir "$baseline_dir"
  --report-dir "$report_dir"
  --backend "$backend"
  --suite "$suite"
)

case "$mode" in
  compare)
    cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin visualcheck -- \
      compare "${common[@]}"
    ;;
  approve)
    cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin visualcheck -- \
      approve "${common[@]}" --reason "$PM_VISUAL_APPROVAL_REASON"
    ;;
  reapprove)
    cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin visualcheck -- \
      approve "${common[@]}" --reason "$PM_VISUAL_APPROVAL_REASON" --replace --rebind
    ;;
esac
