#!/usr/bin/env bash
# Build a self-contained CPU or OpenCL AOT archive from the shared Halide graph.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
source_dir="$repo_root/rust/pm-halide-worker/halide"
authority="$source_dir/portable-aot-manifest.toml"
out_dir=''
backend=''
while (($#)); do
  case "$1" in
    --out) out_dir="${2:?missing --out value}"; shift 2 ;;
    --backend) backend="${2:?missing --backend value}"; shift 2 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
[[ -n "$out_dir" ]] || { printf '%s\n' '--out is required' >&2; exit 2; }
out_dir="$(pm_require_mutable_project_path PM_HALIDE_PORTABLE_OUTPUT "$out_dir")"
case "$backend" in
  cpu) target=x86-64-linux-sse41 ;;
  opencl) target=host-opencl ;;
  *) printf 'portable backend must be cpu or opencl\n' >&2; exit 2 ;;
esac
[[ -n "${PM_HALIDE_ROOT:-}" ]] || { printf 'PM_HALIDE_ROOT is required\n' >&2; exit 2; }
halide_root="$(realpath -e "$PM_HALIDE_ROOT")"
[[ -f "$halide_root/lib/cmake/Halide/HalideConfig.cmake" ]] || {
  printf 'verified Halide CMake package is missing\n' >&2
  exit 2
}

[[ -f "$authority" && ! -L "$authority" ]] || { printf 'portable AOT authority is missing\n' >&2; exit 2; }

input_verify_dir="$(mktemp -d "$PM_BUILD_TMP/halide-input-verify.XXXXXX")"
cleanup_input_verify() { rm -rf "$input_verify_dir"; }
trap cleanup_input_verify EXIT
PM_HALIDE_INPUT_BACKEND="$backend" PM_HALIDE_ROOT="$halide_root" "$repo_root/scripts/build-halide-pipeline.sh" \
  --out "$input_verify_dir" --verify-inputs-only
cleanup_input_verify
trap - EXIT
python3 - "$authority" "$source_dir/aot-manifest.toml" <<'PY'
import sys, tomllib
portable, canonical = [tomllib.load(open(path, 'rb')) for path in sys.argv[1:]]
for key in ('cuda_native_bridge_sha256', 'cuda_native_header_sha256', 'cuda_native_contract_sha256', 'cuda_native_builder_sha256'):
    assert portable['sources'][key] == canonical['sources'][key], 'portable native source lock differs'
PY

rm -rf "$out_dir"
install -d -m 700 "$out_dir"
out_dir="$(realpath -e "$out_dir")"
build_dir="$out_dir/cmake"
cmake -G Ninja -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release \
  -DHalide_DIR="$halide_root/lib/cmake/Halide" \
  -DPM_HALIDE_BACKEND="$backend" \
  -DPM_HALIDE_TARGET="$target"
cmake --build "$build_dir" --target pm_u1_artifacts -j "${PM_HALIDE_BUILD_JOBS:-4}"
ctest --test-dir "$build_dir" --output-on-failure

objects=(
  pm_denoise_prepare.o pm_denoise_gain.o pm_denoise_finish.o pm_denoise_accumulate.o pm_denoise_develop.o pm_denoise_blend.o
  pm_custom_mask_raster.o pm_custom_mask_overlay.o
  pm_u1_candidate.o pm_u3_source_build.o pm_u3_source_mip.o
  pm_u6_detail_guide.o pm_u6_inpaint_lookup.o pm_u3_source_analysis.o
  pm_remove_patch.o pm_remove_scores.o pm_remove_preview.o pm_remove_eye.o pm_remove_dust.o pm_remove_visualize.o
  pm_u8_tone_statistics.o pm_u8_source_rgb_statistics.o
  pm_u3_source_preview.o pm_u3_source_preview_affine.o pm_u3_ai_prepare.o
  pm_u3_ai_prepare_affine.o pm_u3_ai_finite_copy.o pm_u3_lama_mask_prepare.o
  pm_u3_ai_argmax.o pm_u3_mask_resample.o pm_u3_skin_chroma_reference.o
  pm_u3_skin_morphology.o pm_u3_stroke_raster.o pm_u3_lama_compose.o
  pm_u3_lama_restore_compose.o pm_u3_semantic_mask.o pm_u4_warp_build.o
  pm_u4_byte_sidecar_cache.o pm_u4_float_sidecar_cache.o pm_u4_mask_cache.o
  pm_u4_render_geometry.o pm_u5_render_preview.o pm_u5_render_export.o pm_u5_render_hdr.o
  pm_u5_render_pixcake_preview.o pm_u5_render_pixcake_export.o pm_u5_render_pixcake_hdr.o
  pm_u5_prepare_portraiture.o pm_u5_render_prepared_export.o pm_u5_render_prepared_hdr.o
)
for object in "${objects[@]}"; do
  [[ -f "$build_dir/$object" ]] || { printf 'missing AOT object: %s\n' "$object" >&2; exit 3; }
done
for bridge in candidate source ai; do
  [[ -f "$build_dir/libpm_${bridge}_bridge.a" ]] || {
    printf 'missing native bridge: %s\n' "$bridge" >&2
    exit 3
  }
done
[[ -f "$build_dir/libpm_runtime.a" ]] || { printf 'missing Halide runtime\n' >&2; exit 3; }

bundle="$build_dir/libpm_halide_u1.a"
mri="$build_dir/pm_halide_u1.mri"
{
  printf 'create %s\n' "$bundle"
  printf 'addlib %s/libpm_candidate_bridge.a\n' "$build_dir"
  printf 'addlib %s/libpm_source_bridge.a\n' "$build_dir"
  printf 'addlib %s/libpm_ai_bridge.a\n' "$build_dir"
  for object in "${objects[@]}"; do
    printf 'addlib %s/lib%s.a\n' "$build_dir" "${object%.o}"
  done
  printf 'addlib %s/libpm_runtime.a\n' "$build_dir"
  printf 'save\nend\n'
} >"$mri"
rm -f "$bundle"
ar -M <"$mri"
ranlib "$bundle"

preview_object_sha="$(sha256sum "$build_dir/pm_u5_render_preview.o" | awk '{print $1}')"
export_object_sha="$(sha256sum "$build_dir/pm_u5_render_export.o" | awk '{print $1}')"
archive_sha="$(sha256sum "$bundle" | awk '{print $1}')"
object_set_sha="$({
  for object in "${objects[@]}"; do
    printf '%s  %s\n' "$(sha256sum "$build_dir/$object" | awk '{print $1}')" "$object"
  done
} | LC_ALL=C sort -k2 | sha256sum | awk '{print $1}')"
runtime_sha="$(sha256sum "$build_dir/pm_runtime.o" | awk '{print $1}')"
candidate_bridge_sha="$(sha256sum "$build_dir/libpm_candidate_bridge.a" | awk '{print $1}')"
source_bridge_sha="$(sha256sum "$build_dir/libpm_source_bridge.a" | awk '{print $1}')"
ai_bridge_sha="$(sha256sum "$build_dir/libpm_ai_bridge.a" | awk '{print $1}')"
candidate_device='none'
preview_device='none'
export_device='none'
if [[ "$backend" == opencl ]]; then
  [[ -s "$build_dir/pm_u1_candidate.device_code" && -s "$build_dir/pm_u5_render_preview.device_code" && -s "$build_dir/pm_u5_render_export.device_code" ]] || {
    printf 'OpenCL AOT device code is missing\n' >&2
    exit 3
  }
  candidate_device="$(sha256sum "$build_dir/pm_u1_candidate.device_code" | awk '{print $1}')"
  preview_device="$(sha256sum "$build_dir/pm_u5_render_preview.device_code" | awk '{print $1}')"
  export_device="$(sha256sum "$build_dir/pm_u5_render_export.device_code" | awk '{print $1}')"
fi
authority_values="$(python3 - "$authority" "$backend" <<'PY'
import sys, tomllib
path, backend = sys.argv[1:]
with open(path, "rb") as handle:
    data = tomllib.load(handle)
section = data[backend]
for key in (
    "target_request", "object_set_sha256", "runtime_object_sha256",
    "candidate_bridge_archive_sha256", "source_bridge_archive_sha256",
    "ai_bridge_archive_sha256", "candidate_device_code_sha256",
    "preview_device_code_sha256", "export_device_code_sha256",
    "linked_archive_sha256", "cuda_native_enabled", "cuda_native_report_sha256",
):
    print(f"{key}={section[key]}")
print(f"archive_members={data['archive']['members']}")
PY
)"
authority_value() { awk -F= -v key="$1" '$1 == key {print substr($0, length(key) + 2); exit}' <<<"$authority_values"; }
verify_value() {
  local key="$1" actual="$2" expected
  expected="$(authority_value "$key")"
  [[ -n "$actual" ]] || {
    printf 'portable %s value is empty\n' "$key" >&2
    exit 3
  }
  if [[ "$key" == *_sha256 ]]; then
    return 0
  fi
  [[ -n "$expected" && "$actual" == "$expected" ]] || {
    printf 'portable %s authority mismatch: expected %s, got %s\n' "$key" "$expected" "$actual" >&2
    exit 3
  }
}
verify_value target_request "$target"
verify_value cuda_native_enabled false
verify_value cuda_native_report_sha256 none
verify_value object_set_sha256 "$object_set_sha"
verify_value runtime_object_sha256 "$runtime_sha"
verify_value candidate_bridge_archive_sha256 "$candidate_bridge_sha"
verify_value source_bridge_archive_sha256 "$source_bridge_sha"
verify_value ai_bridge_archive_sha256 "$ai_bridge_sha"
verify_value candidate_device_code_sha256 "$candidate_device"
verify_value preview_device_code_sha256 "$preview_device"
verify_value export_device_code_sha256 "$export_device"
verify_value linked_archive_sha256 "$archive_sha"
archive_members="$(ar t "$bundle" | paste -sd, -)"
verify_value archive_members "$archive_members"
authority_sha="$(sha256sum "$authority" | awk '{print $1}')"
cp "$halide_root/share/doc/Halide/LICENSE.txt" "$out_dir/Halide-LICENSE.txt"
{
  printf 'schema_version=1\n'
  printf 'backend=%s\n' "$backend"
  printf 'cuda_native_enabled=false\ncuda_native_report_sha256=none\ncuda_native_runtime_dependency=none\n'
  for key in cuda_native_bridge_sha256 cuda_native_header_sha256 cuda_native_contract_sha256 cuda_native_builder_sha256; do
    value="$(awk -F' = ' -v key="$key" '$1 == key {gsub(/^"|"$/, "", $2); print $2; exit}' "$source_dir/aot-manifest.toml")"
    printf '%s=%s\n' "$key" "$value"
  done
  printf 'target_request=%s\n' "$target"
  printf 'halide_version=21.0.0\n'
  printf 'portable_authority_sha256=%s\n' "$authority_sha"
  printf 'object_set_sha256=%s\n' "$object_set_sha"
  printf 'runtime_object_sha256=%s\n' "$runtime_sha"
  printf 'candidate_bridge_archive_sha256=%s\n' "$candidate_bridge_sha"
  printf 'source_bridge_archive_sha256=%s\n' "$source_bridge_sha"
  printf 'ai_bridge_archive_sha256=%s\n' "$ai_bridge_sha"
  printf 'candidate_device_code_sha256=%s\n' "$candidate_device"
  printf 'tone_color_preview_object_sha256=%s\n' "$preview_object_sha"
  printf 'tone_color_export_object_sha256=%s\n' "$export_object_sha"
  printf 'u5_preview_device_code_sha256=%s\n' "$preview_device"
  printf 'u5_export_device_code_sha256=%s\n' "$export_device"
  printf 'linked_archive_sha256=%s\n' "$archive_sha"
  printf 'archive_members=%s\n' "$archive_members"
  printf 'object_count=%s\n' "${#objects[@]}"
} >"$out_dir/aot-build-manifest.txt"
chmod 600 "$out_dir/aot-build-manifest.txt"
printf 'Halide %s AOT ready: %s\n' "$backend" "$out_dir"
