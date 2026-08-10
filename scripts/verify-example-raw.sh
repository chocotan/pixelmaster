#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
raw_path="${PM_EXAMPLE_RAW:-$repo_root/example-arw/DSC08947.ARW}"

if [[ ! -f "$raw_path" ]]; then
  echo "example RAW is missing: $raw_path" >&2
  echo "Restore example-arw/DSC08947.ARW or set PM_EXAMPLE_RAW." >&2
  exit 2
fi

expected_sha256="f9540f40f384425ac4d8e983c21803c8210aa595ed2dc9b00792c7ac5cac1088"
actual_sha256="$(sha256sum "$raw_path" | awk '{print $1}')"
if [[ "$actual_sha256" != "$expected_sha256" ]]; then
  echo "example RAW SHA-256 mismatch: expected $expected_sha256, got $actual_sha256" >&2
  exit 2
fi

if [[ "${1:-}" != "--release" ]]; then
  PM_RAW_CORPUS="$raw_path" \
    cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine decode::tests -- --nocapture
  exit 0
fi

corpus_dir="$(mktemp -d -t pixelmaster-raw-corpus.XXXXXX)"
trap 'rm -rf "$corpus_dir"' EXIT
cp --reflink=auto "$raw_path" "$corpus_dir/DSC08947.ARW"
cp tests/raw-corpus/DSC08947.example-manifest.json "$corpus_dir/manifest.json"
PM_RAW_CORPUS="$corpus_dir" pnpm verify:release

output_dir="${PM_TONECHECK_OUTPUT:-/tmp/pixelmaster-tonecheck}"
rm -rf "$output_dir"
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin tonecheck -- \
  "$raw_path" "$output_dir"
