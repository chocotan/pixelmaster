#!/usr/bin/env bash
# Build the Qt UI/engine Debian package; model files are supplied separately.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PM_BUILD_ROOT="${PM_BUILD_ROOT:-$repo_root/build}"
source "$repo_root/scripts/lib/worker-version.sh"
export PM_WORKER_DIR="${PM_WORKER_DIR:-$(pm_versioned_worker_dir)}"
qt_build="${PM_QT_BUILD_DIR:-$PM_BUILD_ROOT/qt-build}"

"$repo_root/scripts/build-qt.sh"
cmake -S "$repo_root/qt" -B "$qt_build" \
  -DPM_WORKER_DIR="$PM_WORKER_DIR" \
  -DPM_ENGINE_DIR="$repo_root/src-tauri/target/release"
cmake --build "$qt_build" --parallel "${PM_QT_BUILD_JOBS:-$(nproc)}"
(cd "$qt_build" && cpack -G DEB)

printf 'Debian package: '
realpath "$qt_build"/*.deb
