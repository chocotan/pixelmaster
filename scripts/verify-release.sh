#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ -z "${PM_RAW_CORPUS:-}" ]]; then
  echo "verify:release requires PM_RAW_CORPUS to point to a manifested RAW corpus directory" >&2
  exit 2
fi
if [[ ! -d "$PM_RAW_CORPUS" || ! -f "$PM_RAW_CORPUS/manifest.json" ]]; then
  echo "PM_RAW_CORPUS must be a directory containing manifest.json: $PM_RAW_CORPUS" >&2
  exit 2
fi
export PM_RAW_CORPUS

printf '%s\n' '[release] frontend typecheck and production bundle'
pnpm build

printf '%s\n' '[release] Rust workspace, including mandatory manifested RAW goldens'
cargo test --manifest-path src-tauri/Cargo.toml --workspace

printf '%s\n' '[release] release-mode GPU characterization suite'
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin selftest

printf '%s\n' '[release] custom-protocol application build'
cargo build --manifest-path src-tauri/Cargo.toml --release --features custom-protocol

git diff --check
printf '%s\n' '[release] all mandatory gates passed'
