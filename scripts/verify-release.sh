#!/usr/bin/env bash
set -euo pipefail
unset PM_HALIDE_DEV_AOT_DIR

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

printf '%s\n' '[release] native Qt6 UI build'
pnpm build

printf '%s\n' '[release] Rust workspace, including mandatory manifested RAW goldens'
cargo test --manifest-path src-tauri/Cargo.toml --workspace

printf '%s\n' '[release] product Halide process smoke (requires PM_HALIDE_WORKER + Halide root)'
if [[ -n "${PM_HALIDE_WORKER:-}" && -n "${PM_HALIDE_ROOT:-}" ]]; then
  cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine --release --test product_halide_smoke -- --nocapture
else
  printf '%s\n' '[release] skip product Halide smoke: set PM_HALIDE_WORKER and PM_HALIDE_ROOT to enable'
fi

printf '%s\n' '[release] native pm-engine release library'
cargo build --manifest-path src-tauri/Cargo.toml -p pm-engine --release

if [[ -n "${PM_QT_SMOKE_RAW:-}" ]]; then
  printf '%s\n' '[release] Qt real RAW smoke'
  QT_QPA_PLATFORM=offscreen ./build/qt-build/pixelmaster-qt \
    "$PM_QT_SMOKE_RAW" --grab "$PM_BUILD_ROOT/validation/qt-release-smoke.png"
else
  printf '%s\n' '[release] skip Qt RAW smoke: set PM_QT_SMOKE_RAW to enable'
fi

git diff --check
printf '%s\n' '[release] all mandatory gates passed'
