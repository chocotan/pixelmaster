#!/usr/bin/env bash
# Incremental local build of the default native renderer and Electron app.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="dev"

usage() {
  printf 'Usage: scripts/dev-local-build.sh [--check-one | --dev]\n'
  printf '  --check-one  Check the default SDK and N-API compilation.\n'
  printf '  --dev        Run CPU contracts, build release N-API, and check/build Electron.\n'
}

while (( $# > 0 )); do
  case "$1" in
    --check-one) mode="check-one"; shift ;;
    --dev) mode="dev"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; usage; exit 2 ;;
  esac
done

cd "$repo_root/rust"
if [[ "$mode" == "check-one" ]]; then
  exec cargo check --locked -p pm-napi -p pm-sdk-cli
fi

printf '%s\n' 'Checking CPU shader contracts and building release N-API'
cargo test --locked -p pm-gpu-engine --test shaders
cargo build --locked --release -p pm-napi
node "$repo_root/electron/scripts/copy-napi.cjs"

printf '%s\n' 'Typechecking, testing, and building Electron'
cd "$repo_root/electron"
pnpm run typecheck
pnpm run test
pnpm run build
