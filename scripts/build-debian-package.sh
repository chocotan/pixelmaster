#!/usr/bin/env bash
# Run inside a Debian target container. Source must be an isolated Git snapshot.
set -euo pipefail
source_root="${PM_DEBIAN_SOURCE:?set PM_DEBIAN_SOURCE to an isolated source checkout}"
out="${PM_DEBIAN_OUTPUT:?set PM_DEBIAN_OUTPUT to a new build directory}"
aot="${PM_DEBIAN_AOT:?set PM_DEBIAN_AOT to the attested CPU AOT directory}"
ort="${PM_DEBIAN_ORT:?set PM_DEBIAN_ORT to the existing ONNX Runtime directory}"
: "${PM_MODELS:?set PM_MODELS to the external models directory}"
source /etc/os-release
[[ "$ID" == debian && "$VERSION_ID" == 13 ]] || { echo 'This entry point targets Debian 13 only.' >&2; exit 2; }
[[ ! -e "$out/release" ]] || { echo 'Output release already exists.' >&2; exit 2; }
for tool in cargo cmake ninja git dpkg-shlibdeps readelf python3; do command -v "$tool" >/dev/null; done
source_root="$(realpath -e "$source_root")"
aot="$(realpath -e "$aot")"
ort="$(realpath -e "$ort")"
mkdir -p "$out"
out="$(realpath "$out")"
export CARGO_BUILD_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4 PM_HALIDE_BUILD_JOBS=4
export DPKG_DEB_THREADS_MAX=4 HL_NUM_THREADS=4 RAYON_NUM_THREADS=4
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/cargo}" PM_BUILD_ROOT="$out" PM_BUILD_TMP="$out/tmp"
export PM_QT_BUILD_DIR="$out/qt" PM_WORKER_DIR="$out/workers" PM_QT_RELEASE_DIR="$out/release"
mkdir -p "$PM_BUILD_TMP" "$PM_WORKER_DIR/aot-cpu" "$PM_WORKER_DIR/aot-cuda"
cargo build --locked --manifest-path "$source_root/src-tauri/Cargo.toml" \
  -p pm-engine -p pm-ai --features pm-engine/native-capi,pm-ai/native-capi --release --lib
PM_HALIDE_PORTABLE_AOT_DIR="$aot" cargo build --locked --manifest-path "$source_root/src-tauri/Cargo.toml" \
  -p pm-halide-worker --no-default-features --features halide-cpu --release --bin pm-halide-worker
install -m755 "$CARGO_TARGET_DIR/release/pm-halide-worker" "$PM_WORKER_DIR/pm-halide-worker-cpu"
install -m644 "$aot/aot-build-manifest.txt" "$PM_WORKER_DIR/aot-cpu/"
# Current Qt install rules read the shared Halide license from aot-cuda only.
install -m644 "$aot/Halide-LICENSE.txt" "$PM_WORKER_DIR/aot-cuda/"
mkdir -p "$PM_QT_BUILD_DIR"
[[ ! -e "$PM_QT_BUILD_DIR/onnxruntime-gpu" ]] || { echo 'ORT staging already exists.' >&2; exit 2; }
cp -a "$ort" "$PM_QT_BUILD_DIR/onnxruntime-gpu"
cmake -S "$source_root/qt" -B "$PM_QT_BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPM_ENGINE_DIR="$CARGO_TARGET_DIR/release" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$PM_QT_BUILD_DIR" --parallel 4
PM_QT_PACKAGE_SKIP_BUILD=1 "$source_root/scripts/build-qt-package.sh"
printf '%s\n' 'Debian 13 amd64; release Qt/native C API and CPU worker with attested optimized AOT; models external.' > "$PM_QT_RELEASE_DIR/DEBIAN-TARGET.txt"
