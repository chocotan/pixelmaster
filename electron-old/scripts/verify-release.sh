#!/usr/bin/env bash
set -euo pipefail
export TURBOJPEG_SOURCE="${TURBOJPEG_SOURCE:-pkg-config}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"

if [[ -z "${PM_RAW_CORPUS:-}" ]]; then
  echo "verify:release requires PM_RAW_CORPUS to point to a manifested RAW corpus directory" >&2
  exit 2
fi
if [[ ! -d "$PM_RAW_CORPUS" || ! -f "$PM_RAW_CORPUS/manifest.json" ]]; then
  echo "PM_RAW_CORPUS must be a directory containing manifest.json: $PM_RAW_CORPUS" >&2
  exit 2
fi
export PM_RAW_CORPUS

printf '%s\n' '[release] Rust workspace tests, including mandatory manifested RAW goldens'
cargo test --manifest-path rust/Cargo.toml --workspace

printf '%s\n' '[release] Electron N-API, typecheck, unit tests, and frontend bundle'
pnpm run electron:build:napi
pnpm run electron:test
pnpm run electron:build

printf '%s\n' '[release] Electron headless E2E smoke'
xvfb-run -a ./electron/node_modules/.bin/electron ./electron/scripts/smoke-e2e.cjs

git diff --check
printf '%s\n' '[release] all mandatory gates passed'
