#!/usr/bin/env bash
# Build and package the gpui mainline. Reuses the qualified Halide workers when present.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_root="${PM_BUILD_ROOT:-$repo_root/build}"
source "$repo_root/scripts/lib/worker-version.sh"
worker_dir="${PM_WORKER_DIR:-$build_root/backend-workers-$PM_WORKER_VERSION}"
package_dir="${PM_GPUI_PACKAGE_DIR:-$build_root/pixelmaster-gpui}"

mkdir -p "$build_root"
worker_missing=1
for backend in cuda opencl cpu; do
  if [[ -x "$worker_dir/pm-halide-worker-$backend" ]]; then
    worker_missing=0
  fi
done
if (( worker_missing )); then
  if [[ -n "${PM_HALIDE_ROOT:-}" ]]; then
    "$repo_root/scripts/build-halide-backend-workers.sh" --out "$worker_dir"
  else
    printf 'missing Halide workers in %s; set PM_HALIDE_ROOT to build them\n' "$worker_dir" >&2
    exit 2
  fi
fi

printf '%s\n' '== gpui release build =='
cargo build --manifest-path "$repo_root/gpui/Cargo.toml" --release

rm -rf "$package_dir"
mkdir -p "$package_dir/halide-workers"
install -m 755 "$repo_root/gpui/target/release/pixelmaster-gpui" "$package_dir/pixelmaster-gpui"
mkdir -p "$package_dir/licenses"
install -m 644 "$repo_root/docs/third-party/lightcraft-LICENSE-MIT.txt" \
  "$package_dir/licenses/lightcraft-LICENSE-MIT.txt"
for backend in cuda opencl cpu; do
  if [[ -x "$worker_dir/pm-halide-worker-$backend" ]]; then
    install -m 755 "$worker_dir/pm-halide-worker-$backend" "$package_dir/halide-workers/pm-halide-worker-$backend"
  fi
done

# Models（约 18 GB，docs/08 合规清单单独管理）：本地打包用符号链接指向仓库 models/，
# 发布 tar 包由 verify-halide-release.sh 打包时排除（--exclude='pixelmaster-gpui/models'）。
if [[ -d "$repo_root/models" ]]; then
  ln -sfn "$repo_root/models" "$package_dir/models"
fi
if [[ -f "$repo_root/config/model-manifest.json" ]]; then
  install -m 644 "$repo_root/config/model-manifest.json" "$package_dir/model-manifest.json"
fi
# ONNX Runtime is resolved by pm-ai via <exe>/onnxruntime-gpu/lib at runtime,
# matching the Qt package layout when a qualified bundle is available.
if [[ -d "$build_root/onnxruntime-gpu/lib" ]]; then
  cp -a "$build_root/onnxruntime-gpu" "$package_dir/onnxruntime-gpu"
fi

printf 'gpui package: %s\n' "$package_dir"
