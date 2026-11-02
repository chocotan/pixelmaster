#!/usr/bin/env bash
# Native Qt release artifacts. Models are supplied separately through PM_MODELS.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PM_BUILD_ROOT="${PM_BUILD_ROOT:-$repo_root/build}"
source "$repo_root/scripts/lib/worker-version.sh"
export PM_WORKER_DIR="${PM_WORKER_DIR:-$(pm_versioned_worker_dir)}"
qt_build="${PM_QT_BUILD_DIR:-$PM_BUILD_ROOT/qt-build}"
fail() { printf 'Qt package: %s\n' "$*" >&2; exit 2; }
for tool in cmake tar readelf dpkg-deb dpkg-shlibdeps python3; do
  command -v "$tool" >/dev/null || fail "missing tool: $tool"
done
if [[ "${PM_QT_PACKAGE_SKIP_BUILD:-0}" != 1 ]]; then
  "$repo_root/scripts/build-qt.sh"
fi
[[ -f "$qt_build/cmake_install.cmake" ]] || fail "missing Qt install rules: $qt_build/cmake_install.cmake"
release="${PM_QT_RELEASE_DIR:-$PM_BUILD_ROOT/pixelmaster-qt-release-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
[[ ! -e "$release" ]] || fail "release directory already exists: $release"
mkdir -p "$release"
release="$(realpath "$release")"
stage="$release/pixelmaster-qt"
cmake --install "$qt_build" --prefix "$stage"
for path in bin/pixelmaster-qt lib/libpm_engine.so lib/libpm_ai.so bin/onnxruntime-gpu/lib/libonnxruntime.so share/applications/pixelmaster.desktop; do
  [[ -f "$stage/$path" ]] || fail "missing installed runtime: $path"
done
worker_count=0
for backend in cuda opencl cpu; do
  if [[ -x "$stage/bin/pm-halide-worker-$backend" ]]; then
    cmp -s "$stage/bin/pm-halide-worker-$backend" "$PM_WORKER_DIR/pm-halide-worker-$backend" || fail "installed $backend worker differs from selected worker directory: $PM_WORKER_DIR"
    worker_count=$((worker_count + 1))
  fi
done
((worker_count)) || fail 'no installed Halide worker'
# Only runtime libraries and notices belong in the ORT redistributable.
rm -rf "$stage/bin/onnxruntime-gpu/include" "$stage/bin/onnxruntime-gpu/lib/cmake" "$stage/bin/onnxruntime-gpu/lib/pkgconfig"
licenses="$stage/share/licenses/pixelmaster"
mkdir -p "$licenses"
for notice in lightcraft-LICENSE-MIT.txt lucide-LICENSE-ISC.txt; do
  install -m 644 "$repo_root/docs/third-party/$notice" "$licenses/$notice"
done
halide_notice="$(find "$stage/lib/PixelMaster" -name Halide-LICENSE.txt -print -quit)"
[[ -n "$halide_notice" ]] || fail 'missing Halide license from installed worker set'
install -m 644 "$halide_notice" "$licenses/Halide-LICENSE.txt"
for notice in LICENSE ThirdPartyNotices.txt; do
  [[ -f "$stage/bin/onnxruntime-gpu/$notice" ]] || fail "missing ONNX Runtime notice: $notice"
  install -m 644 "$stage/bin/onnxruntime-gpu/$notice" "$licenses/onnxruntime-$notice"
done
install -m 644 "$repo_root/config/model-manifest.json" "$stage/bin/model-manifest.json"
# A generic theme icon is available on both GNOME and KDE without installing assets.
python3 - "$stage/share/applications/pixelmaster.desktop" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
p.write_text(p.read_text().replace('Icon=pixelmaster\n', 'Icon=applications-graphics\n'))
PY
cat > "$stage/README.txt" <<'EOF'
PixelMaster Qt native Linux release
Run: PM_MODELS=/absolute/path/to/models ./bin/pixelmaster-qt [photo]
Models (about 18 GB) and private keys are not distributed in this archive.
Qt 6 (Core, Gui, Widgets, Concurrent, Svg and platform plugins), LibRaw,
libstdc++, glibc and graphics libraries must be installed on the host.
ONNX Runtime with CPU fallback and Halide workers are bundled. CUDA/TensorRT
providers additionally require compatible NVIDIA/CUDA/cuDNN/TensorRT libraries.
See NATIVE-DEPENDENCIES.txt for the exact ABI requirements of this build.
The desktop entry uses pixelmaster-qt from PATH; the .deb supplies that link.
The tar archive needs no system installation: use the executable above.
EOF
# Record ELF metadata, including optional GPU providers, without shipping build paths.
: > "$stage/NATIVE-DEPENDENCIES.txt"
elfs=()
while IFS= read -r -d '' path; do
  if readelf -h "$path" >/dev/null 2>&1; then
    elfs+=("$path")
    printf '\n%s\n' "${path#"$stage/"}" >> "$stage/NATIVE-DEPENDENCIES.txt"
    readelf -d "$path" | awk '/NEEDED|RPATH|RUNPATH/' >> "$stage/NATIVE-DEPENDENCIES.txt"
    readelf --version-info "$path" | awk '/Name: (GLIBC_|GLIBCXX_|CXXABI_)/' >> "$stage/NATIVE-DEPENDENCIES.txt"
  fi
done < <(find "$stage" -type f -print0)
{
  printf 'frozen_utc=%s\nqt_build=%s\nworker_dir=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$qt_build" "$PM_WORKER_DIR"
  printf 'git_head=%s\n' "$(git -C "$repo_root" rev-parse HEAD)"
  printf 'tracked_source_diff_sha256='
  git -C "$repo_root" diff HEAD -- qt src-tauri | sha256sum
  printf '\nsource_files_sha256\n'
  git -C "$repo_root" ls-files -z --cached --others --exclude-standard -- qt src-tauri | python3 -I -c 'import hashlib,pathlib,sys; root=pathlib.Path(sys.argv[1]); names=sorted(set(sys.stdin.buffer.read().split(b"\0"))); [(print(hashlib.sha256((root / name.decode()).read_bytes()).hexdigest(), name.decode())) for name in names if name and (root / name.decode()).is_file()]' "$repo_root"
  printf '\npackaged_runtime_sha256\n'
  (cd "$stage" && sha256sum bin/pixelmaster-qt lib/libpm_engine.so lib/libpm_ai.so bin/pm-halide-worker-* bin/onnxruntime-gpu/lib/*.so*)
} > "$release/BUILD-IDENTITY.txt"
"$repo_root/scripts/verify-qt-package.sh" "$stage" "$release/verification"
tar -C "$release" -czf "$release/pixelmaster-qt-linux-$(uname -m).tar.gz" pixelmaster-qt
# Use a private Debian context. Never consult or change a user's desktop/system files.
mkdir -p "$release/debian"
cat > "$release/debian/control" <<'EOF'
Source: pixelmaster
Section: graphics
Priority: optional
Maintainer: PixelMaster

Package: pixelmaster
Architecture: any
Description: Native Qt RAW photo editor
EOF
scan=()
for path in "${elfs[@]}"; do
  # GPU providers are optional dlopen modules; their vendor SDKs are host supplied.
  [[ "$path" == *libonnxruntime_providers_* ]] || scan+=("-e$path")
done
if (cd "$release" && dpkg-shlibdeps -O -l"$stage/lib" "${scan[@]}") > "$release/shlibdeps.txt" 2> "$release/shlibdeps.log"; then
  depends="$(awk -F= '/^shlibs:Depends=/ {print substr($0, index($0, "=")+1)}' "$release/shlibdeps.txt")"
else
  [[ -n "${PM_DEB_DEPENDS:-}" ]] || fail "Debian dependency scan failed; tar is ready. See $release/shlibdeps.log. Build on Debian, or explicitly set PM_DEB_DEPENDS for a local unqualified .deb."
  depends="$PM_DEB_DEPENDS"
  printf '%s\n' 'Explicit PM_DEB_DEPENDS; dependency resolution/installation is NOT Debian-qualified.' > "$release/DEBIAN-NOT-QUALIFIED.txt"
fi
[[ -n "$depends" && "$depends" != *$'\n'* && "$depends" != *$'\r'* ]] || fail 'Depends must be a nonempty single line'
version="$(awk '/^CMAKE_PROJECT_VERSION:STATIC=/ {sub(/^[^=]*=/, ""); print}' "$qt_build/CMakeCache.txt")"
[[ "$version" =~ ^[0-9][0-9A-Za-z.+:~_-]*$ ]] || fail "invalid/missing package version: $version"
debroot="$release/deb-root"
mkdir -p "$debroot/opt" "$debroot/usr/bin" "$debroot/usr/share/applications" "$debroot/DEBIAN"
cp -a "$stage" "$debroot/opt/pixelmaster"
if [[ -f "$release/DEBIAN-NOT-QUALIFIED.txt" ]]; then
  mkdir -p "$debroot/usr/share/doc/pixelmaster"
  install -m 644 "$release/DEBIAN-NOT-QUALIFIED.txt" "$debroot/usr/share/doc/pixelmaster/BUILD-QUALIFICATION.txt"
fi
ln -s /opt/pixelmaster/bin/pixelmaster-qt "$debroot/usr/bin/pixelmaster-qt"
install -m 644 "$stage/share/applications/pixelmaster.desktop" "$debroot/usr/share/applications/pixelmaster.desktop"
cat > "$debroot/DEBIAN/control" <<EOF
Package: pixelmaster
Version: $version
Section: graphics
Priority: optional
Architecture: $(dpkg --print-architecture)
Maintainer: PixelMaster
Depends: $depends
Installed-Size: $(du -sk "$debroot/opt" | awk '{print $1}')
Description: Native Qt RAW photo editor
 Models are external and configured through PM_MODELS.
 ONNX Runtime CPU and Halide workers are included; GPU SDKs are optional.
EOF
dpkg-deb --root-owner-group --build "$debroot" "$release/pixelmaster_${version}_$(dpkg --print-architecture).deb"
(cd "$release" && sha256sum ./*.tar.gz ./*.deb > SHA256SUMS)
printf 'Qt release: %s\n' "$release"
