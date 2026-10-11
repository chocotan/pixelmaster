#!/usr/bin/env bash
# Build one incremental CUDA AOT tree and a debug-only worker for interactive tuning.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
source_dir="$repo_root/src-tauri/pm-halide-worker/halide"
out_dir="$PM_BUILD_ROOT/dev/halide-cuda"
while (($#)); do
  case "$1" in
    --out) out_dir="${2:?missing --out value}"; shift 2 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
out_dir="$(pm_require_mutable_build_path PM_HALIDE_DEV_OUTPUT "$out_dir")"
[[ -n "${PM_HALIDE_ROOT:-}" ]] || { printf 'PM_HALIDE_ROOT is required\n' >&2; exit 2; }
halide_root="$(realpath -e "$PM_HALIDE_ROOT")"
[[ -f "$halide_root/lib/cmake/Halide/HalideConfig.cmake" ]] || {
  printf 'verified Halide CMake package is missing\n' >&2
  exit 2
}
install -d -m 700 "$out_dir"
out_dir="$(realpath -e "$out_dir")"
build_dir="$out_dir/cmake"
if [[ ! -f "$build_dir/build.ninja" ]]; then
  cmake -G Ninja -S "$source_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DHalide_DIR="$halide_root/lib/cmake/Halide" \
    -DPM_HALIDE_BACKEND=cuda \
    -DPM_HALIDE_TARGET=host-cuda-cuda_capability_86
fi
for expected in \
  "CMAKE_HOME_DIRECTORY:INTERNAL=$source_dir" \
  "PM_HALIDE_BACKEND:STRING=cuda" \
  "PM_HALIDE_TARGET:STRING=host-cuda-cuda_capability_86"; do
  grep -Fxq "$expected" "$build_dir/CMakeCache.txt" || {
    printf 'development AOT directory has the wrong CMake identity: %s\n' "$expected" >&2
    exit 3
  }
done
cached_halide_dir="$(awk -F= '$1 ~ /^Halide_DIR:/ {print substr($0, index($0, "=") + 1); exit}' \
  "$build_dir/CMakeCache.txt")"
expected_halide_dir="$halide_root/lib/cmake/Halide"
[[ "$cached_halide_dir" == "$expected_halide_dir" ]] || {
  printf 'development AOT directory uses Halide_DIR=%s, expected %s\n' \
    "$cached_halide_dir" "$expected_halide_dir" >&2
  exit 3
}
cmake --build "$build_dir" --target pm_u1_artifacts \
  -j "${PM_HALIDE_DEV_JOBS:-2}"
ctest --test-dir "$build_dir" --output-on-failure

objects=(
  pm_denoise_prepare pm_denoise_gain pm_denoise_finish pm_denoise_accumulate pm_denoise_develop pm_denoise_blend
  pm_custom_mask_raster pm_custom_mask_overlay
  pm_u3_source_build pm_u3_source_mip pm_u6_detail_guide
  pm_u6_inpaint_lookup pm_u3_source_analysis pm_u8_tone_statistics
  pm_remove_patch pm_remove_scores pm_remove_preview pm_remove_eye pm_remove_dust pm_remove_visualize
  pm_u8_source_rgb_statistics pm_u3_source_preview
  pm_u3_source_preview_affine pm_u3_ai_prepare pm_u3_ai_prepare_affine
  pm_u3_ai_finite_copy pm_u3_lama_mask_prepare pm_u3_ai_argmax
  pm_u3_mask_resample pm_u3_skin_chroma_reference pm_u3_skin_morphology
  pm_u3_stroke_raster pm_u3_lama_compose pm_u3_lama_restore_compose
  pm_u3_semantic_mask pm_u4_warp_build pm_u4_byte_sidecar_cache
  pm_u4_float_sidecar_cache pm_u4_mask_cache pm_u4_render_geometry
  pm_u5_render_preview pm_u5_render_export pm_u5_render_hdr
)
for archive in pm_candidate_bridge pm_source_bridge pm_ai_bridge pm_u1_candidate pm_runtime; do
  [[ -f "$build_dir/lib${archive}.a" ]] || {
    printf 'missing development AOT archive: lib%s.a\n' "$archive" >&2
    exit 3
  }
done
for object in "${objects[@]}"; do
  [[ -f "$build_dir/lib${object}.a" && -f "$build_dir/${object}.o" ]] || {
    printf 'missing development AOT object: %s\n' "$object" >&2
    exit 3
  }
done

bundle="$build_dir/libpm_halide_u1.a"
mri="$build_dir/pm_halide_dev.mri"
{
  printf 'create %s\n' "$bundle"
  printf 'addlib %s/libpm_candidate_bridge.a\n' "$build_dir"
  printf 'addlib %s/libpm_source_bridge.a\n' "$build_dir"
  printf 'addlib %s/libpm_ai_bridge.a\n' "$build_dir"
  printf 'addlib %s/libpm_u1_candidate.a\n' "$build_dir"
  for object in "${objects[@]}"; do
    printf 'addlib %s/lib%s.a\n' "$build_dir" "$object"
  done
  printf 'addlib %s/libpm_runtime.a\n' "$build_dir"
  printf 'save\nend\n'
} >"$mri"
rm -f "$bundle"
ar -M <"$mri"
ranlib "$bundle"
mapfile -t duplicate_members < <(ar t "$bundle" | sort | uniq -d)
(( ${#duplicate_members[@]} == 0 )) || {
  printf 'duplicate development archive member: %s\n' "${duplicate_members[@]}" >&2
  exit 3
}
expected_members=(
  candidate_bridge.cpp.o source_bridge.cpp.o denoise_bridge.cpp.o ai_bridge.cpp.o
  pm_u1_candidate.o pm_runtime.o
)
for object in "${objects[@]}"; do expected_members+=("${object}.o"); done
if ! diff -u \
  <(printf '%s\n' "${expected_members[@]}" | sort) \
  <(ar t "$bundle" | sort); then
  printf 'development archive member set differs from the AOT allowlist\n' >&2
  exit 3
fi
archive_sha="$(sha256sum "$bundle" | awk '{print $1}')"
preview_object_sha="$(sha256sum "$build_dir/pm_u5_render_preview.o" | awk '{print $1}')"
export_object_sha="$(sha256sum "$build_dir/pm_u5_render_export.o" | awk '{print $1}')"
hdr_object_sha="$(sha256sum "$build_dir/pm_u5_render_hdr.o" | awk '{print $1}')"
preview_device_sha="$(sha256sum "$build_dir/pm_u5_render_preview.device_code" | awk '{print $1}')"
export_device_sha="$(sha256sum "$build_dir/pm_u5_render_export.device_code" | awk '{print $1}')"
hdr_device_sha="$(sha256sum "$build_dir/pm_u5_render_hdr.device_code" | awk '{print $1}')"
cat >"$out_dir/aot-build-manifest.txt" <<EOF
schema_version=dev-1
backend=cuda
target_request=host-cuda-cuda_capability_86
tone_color_preview_object_sha256=$preview_object_sha
tone_color_export_object_sha256=$export_object_sha
tone_color_hdr_object_sha256=$hdr_object_sha
u5_preview_device_code_sha256=$preview_device_sha
u5_export_device_code_sha256=$export_device_sha
u5_hdr_device_code_sha256=$hdr_device_sha
linked_archive_sha256=$archive_sha
EOF
chmod 600 "$out_dir/aot-build-manifest.txt"
cp "$halide_root/share/doc/Halide/LICENSE.txt" "$out_dir/Halide-LICENSE.txt"
chmod 600 "$out_dir/Halide-LICENSE.txt"

cargo_target="$out_dir/cargo"
PM_HALIDE_DEV_AOT_DIR="$out_dir" \
PM_HALIDE_ROOT="$halide_root" \
CARGO_TARGET_DIR="$cargo_target" \
  cargo build --manifest-path "$repo_root/src-tauri/Cargo.toml" \
    -p pm-halide-worker --no-default-features --features halide-aot \
    --bin pm-halide-worker
worker="$cargo_target/debug/pm-halide-worker"
install -m 755 "$worker" "$out_dir/pm-halide-worker-cuda-dev"
printf 'Halide CUDA development worker ready: %s\n' \
  "$out_dir/pm-halide-worker-cuda-dev"
printf 'Use: PM_HALIDE_WORKER=%s ./scripts/build-gpui.sh\n' \
  "$out_dir/pm-halide-worker-cuda-dev"
