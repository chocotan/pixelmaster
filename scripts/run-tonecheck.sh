#!/usr/bin/env bash
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"

mode="${1:-default}"
case "$mode" in
  default)
    output_dir="${PM_TONECHECK_OUTPUT:-$PM_BUILD_ROOT/tonecheck}"
    ;;
  halide)
    [[ -n "${PM_HALIDE_WORKER:-}" ]] || {
      printf 'PM_HALIDE_WORKER is required for halide tonecheck\n' >&2
      exit 2
    }
    output_dir="${PM_TONECHECK_OUTPUT:-$PM_BUILD_ROOT/halide-tonecheck}"
    ;;
  *)
    printf 'usage: %s [default|halide]\n' "$0" >&2
    exit 2
    ;;
esac

output_dir="$(pm_require_mutable_build_path PM_TONECHECK_OUTPUT "$output_dir")"
raw_file="${PM_RAW_FILE:-$repo_root/example-arw/DSC08947.ARW}"

exec cargo run --manifest-path "$repo_root/src-tauri/Cargo.toml" \
  -p pm-engine --release --bin tonecheck -- "$raw_file" "$output_dir"
