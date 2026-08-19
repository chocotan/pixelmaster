#!/usr/bin/env bash
# Build the native Qt application and produce a self-contained Debian package.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PM_BUILD_ROOT="${PM_BUILD_ROOT:-$repo_root/build}"
export PM_QT_WORKER_DIR="${PM_QT_WORKER_DIR:-$PM_BUILD_ROOT/workers/rev16}"

"$repo_root/scripts/build-qt.sh"
cmake -S "$repo_root/qt" -B "$PM_BUILD_ROOT/qt-build" \
  -DPM_WORKER_DIR="$PM_QT_WORKER_DIR" \
  -DPM_ENGINE_DIR="$repo_root/src-tauri/target/release"
cmake --build "$PM_BUILD_ROOT/qt-build" --parallel "${PM_QT_BUILD_JOBS:-$(nproc)}"
(cd "$PM_BUILD_ROOT/qt-build" && cpack -G DEB)

printf 'Debian package: '
realpath "$PM_BUILD_ROOT/qt-build"/*.deb
