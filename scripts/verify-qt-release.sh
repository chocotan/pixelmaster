#!/usr/bin/env bash
# Native Qt release-package verification. Halide algorithm qualification remains
# in verify-halide-{aot,protocol,long-session}. This gate owns the desktop bundle.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
source "$repo_root/scripts/lib/worker-version.sh"
worker_dir="${PM_WORKER_DIR:-$(pm_versioned_worker_dir)}"
evidence="${PM_QT_RELEASE_EVIDENCE:-$PM_BUILD_ROOT/evidence/qt-release}"
root="$PM_BUILD_TMP/qt-release-root"

mkdir -p "$evidence"
rm -rf "$root"
mkdir -p "$root"
PM_WORKER_DIR="$worker_dir" "$repo_root/scripts/build-qt-package.sh" \
  >"$evidence/build.log" 2>&1

deb=("$PM_BUILD_ROOT"/qt-build/pixelmaster_*.deb)
((${#deb[@]} == 1)) || { echo "expected one Qt Debian package" >&2; exit 1; }
dpkg-deb --contents "${deb[0]}" >"$evidence/contents.txt"
dpkg-deb --extract "${deb[0]}" "$root"

app="$root/usr/bin/pixelmaster-qt"
engine="$root/usr/lib/libpm_engine.so"
ai="$root/usr/lib/libpm_ai.so"
for file in "$app" "$engine" "$ai" "$root/usr/share/applications/pixelmaster.desktop"; do
  [[ -f "$file" && ! -L "$file" ]] || { echo "missing package file: $file" >&2; exit 1; }
done
[[ -x "$app" ]] || { echo "Qt app is not executable" >&2; exit 1; }
for backend in cuda opencl cpu; do
  bundled="$root/usr/bin/pm-halide-worker-$backend"
  source="$worker_dir/pm-halide-worker-$backend"
  [[ -x "$bundled" && -x "$source" ]] || { echo "missing $backend worker" >&2; exit 1; }
  cmp -s "$source" "$bundled" || { echo "$backend worker changed in package" >&2; exit 1; }
done
grep -Fxq 'Exec=pixelmaster-qt %F' "$root/usr/share/applications/pixelmaster.desktop"
if ldd "$app" | grep -q 'not found'; then
  ldd "$app" >&2
  exit 1
fi

if [[ -n "${PM_QT_SMOKE_RAW:-}" ]]; then
  QT_QPA_PLATFORM=offscreen timeout 120 "$app" "$PM_QT_SMOKE_RAW" \
    --grab "$evidence/real-raw-smoke.png"
  [[ -s "$evidence/real-raw-smoke.png" ]] || exit 1
fi

{
  printf 'qt-release=passed\n'
  printf 'deb=%s\n' "$(basename "${deb[0]}")"
  printf 'deb_sha256=%s\n' "$(sha256sum "${deb[0]}" | awk '{print $1}')"
  printf 'app_sha256=%s\n' "$(sha256sum "$app" | awk '{print $1}')"
  printf 'engine_sha256=%s\n' "$(sha256sum "$engine" | awk '{print $1}')"
  printf 'ai_sha256=%s\n' "$(sha256sum "$ai" | awk '{print $1}')"
  printf 'raw_smoke=%s\n' "$([[ -n "${PM_QT_SMOKE_RAW:-}" ]] && echo passed || echo skipped)"
} >"$evidence/gate-summary.txt"
cat "$evidence/gate-summary.txt"
