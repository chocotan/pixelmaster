#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
manifest="$repo_root/src-tauri/pm-halide-worker/halide/aot-manifest.toml"
source_dir="$repo_root/src-tauri/pm-halide-worker/halide"
out_dir="/tmp/pixelmaster-halide-u1"

while (( $# > 0 )); do
  case "$1" in
    --out)
      out_dir="${2:?missing value after --out}"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -n "${PM_HALIDE_ARCHIVE:-}" && -n "${PM_HALIDE_ROOT:-}" ]]; then
  echo "set exactly one of PM_HALIDE_ARCHIVE or PM_HALIDE_ROOT" >&2
  exit 2
fi
if [[ -z "${PM_HALIDE_ARCHIVE:-}" && -z "${PM_HALIDE_ROOT:-}" ]]; then
  echo "set PM_HALIDE_ARCHIVE to the official Halide 21 archive or PM_HALIDE_ROOT to its verified extraction" >&2
  exit 2
fi

manifest_value() {
  local key="$1"
  awk -F' = ' -v key="$key" '$1 == key {gsub(/^"|"$/, "", $2); print $2; exit}' "$manifest"
}

verify_hash() {
  local path="$1"
  local expected="$2"
  local actual
  [[ -f "$path" ]] || { echo "required Halide file is missing: $path" >&2; exit 3; }
  actual="$(sha256sum "$path" | awk '{print $1}')"
  [[ "$actual" == "$expected" ]] || {
    echo "SHA-256 mismatch for $path: expected $expected, got $actual" >&2
    exit 3
  }
}

verify_source() {
  local relative="$1"
  local key="$2"
  verify_hash "$repo_root/$relative" "$(manifest_value "$key")"
}

mkdir -p "$out_dir"
out_dir="$(realpath "$out_dir")"

if [[ -n "${PM_HALIDE_ARCHIVE:-}" ]]; then
  archive="$(realpath "$PM_HALIDE_ARCHIVE")"
  verify_hash "$archive" "$(manifest_value archive_sha256)"
  rm -rf "$out_dir/toolchain"
  mkdir -p "$out_dir/toolchain"
  tar -xzf "$archive" -C "$out_dir/toolchain"
  mapfile -t extracted_roots < <(find "$out_dir/toolchain" -mindepth 1 -maxdepth 1 -type d -print)
  if (( ${#extracted_roots[@]} != 1 )); then
    echo "official archive must contain exactly one top-level directory" >&2
    exit 3
  fi
  halide_root="${extracted_roots[0]}"
else
  halide_root="$(realpath "$PM_HALIDE_ROOT")"
fi

verify_hash "$halide_root/lib/libHalide.a" "$(manifest_value lib_halide_a_sha256)"
verify_hash "$halide_root/lib/libHalide.so.21.0.0" "$(manifest_value lib_halide_so_sha256)"
verify_hash "$halide_root/include/Halide.h" "$(manifest_value halide_h_sha256)"
verify_hash "$halide_root/include/HalideRuntime.h" "$(manifest_value runtime_h_sha256)"
verify_hash "$halide_root/include/HalideBuffer.h" "$(manifest_value buffer_h_sha256)"
verify_hash "$halide_root/lib/cmake/Halide/HalideConfig.cmake" "$(manifest_value cmake_config_sha256)"
verify_hash "$halide_root/share/doc/Halide/LICENSE.txt" "$(manifest_value license_sha256)"
verify_hash "$halide_root/bin/gengen" "$(manifest_value gengen_sha256)"
verify_hash "$halide_root/bin/get_host_target" "$(manifest_value host_target_tool_sha256)"

verify_source "src-tauri/pm-halide-worker/halide/generator/pm_generators.cpp" generator_sha256
verify_source "src-tauri/pm-halide-worker/halide/generator/source_cache.cpp" source_cache_sha256
verify_source "src-tauri/pm-halide-worker/halide/generator/ai_host.cpp" ai_host_sha256
verify_source "src-tauri/pm-halide-worker/halide/runtime/candidate_bridge.cpp" bridge_sha256
verify_source "src-tauri/pm-halide-worker/halide/runtime/source_bridge.cpp" source_bridge_sha256
verify_source "src-tauri/pm-halide-worker/halide/runtime/ai_bridge.cpp" ai_bridge_sha256
verify_source "src-tauri/pm-halide-worker/halide/tests/generator_contract.cpp" generator_contract_sha256
verify_source "src-tauri/pm-halide-worker/halide/resource-budget.toml" resource_budget_sha256
verify_source "src-tauri/pm-halide-worker/halide/CMakeLists.txt" cmake_sha256

if grep -Fq 'Buffer<uint16_t> source_bits;' \
  src-tauri/pm-halide-worker/halide/runtime/source_bridge.cpp; then
  echo "source cache must not retain the consumed RGBA-f16 input buffer" >&2
  exit 3
fi
grep -Fq 'auto source_bits = Buffer<uint16_t>::make_interleaved' \
  src-tauri/pm-halide-worker/halide/runtime/source_bridge.cpp || {
  echo "source cache build is missing its scoped RGBA-f16 input" >&2
  exit 3
}

build_dir="$out_dir/cmake"
cmake -G Ninja -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release \
  -DHalide_DIR="$halide_root/lib/cmake/Halide" \
  -DPM_HALIDE_TARGET="$(manifest_value target_request)"
cmake --build "$build_dir" --target pm_u1_artifacts -j "${PM_HALIDE_BUILD_JOBS:-4}"
ctest --test-dir "$build_dir" --output-on-failure

for artifact in \
  "$build_dir/libpm_candidate_bridge.a" \
  "$build_dir/libpm_source_bridge.a" \
  "$build_dir/libpm_ai_bridge.a" \
  "$build_dir/libpm_u1_candidate.a" \
  "$build_dir/libpm_runtime.a" \
  "$build_dir/pm_u1_candidate.o" \
  "$build_dir/pm_runtime.o" \
  "$build_dir/pm_u1_candidate.h" \
  "$build_dir/pm_u1_candidate.device_code" \
  "$build_dir/pm_u1_candidate.stmt" \
  "$build_dir/pm_u3_generator_contract"; do
  [[ -f "$artifact" ]] || { echo "missing generated AOT artifact: $artifact" >&2; exit 4; }
done

bundle="$build_dir/libpm_halide_u1.a"
mri="$build_dir/pm_halide_u1.mri"
cat >"$mri" <<EOF
create $bundle
addlib $build_dir/libpm_candidate_bridge.a
addlib $build_dir/libpm_source_bridge.a
addlib $build_dir/libpm_ai_bridge.a
addlib $build_dir/libpm_u1_candidate.a
addlib $build_dir/libpm_u3_source_build.a
addlib $build_dir/libpm_u3_source_mip.a
addlib $build_dir/libpm_u3_source_analysis.a
addlib $build_dir/libpm_u3_source_preview.a
addlib $build_dir/libpm_u3_source_preview_affine.a
addlib $build_dir/libpm_u3_ai_prepare.a
addlib $build_dir/libpm_u3_ai_prepare_affine.a
addlib $build_dir/libpm_u3_ai_finite_copy.a
addlib $build_dir/libpm_u3_lama_mask_prepare.a
addlib $build_dir/libpm_u3_ai_argmax.a
addlib $build_dir/libpm_u3_mask_resample.a
addlib $build_dir/libpm_u3_skin_chroma_reference.a
addlib $build_dir/libpm_u3_skin_morphology.a
addlib $build_dir/libpm_u3_stroke_raster.a
addlib $build_dir/libpm_u3_lama_compose.a
addlib $build_dir/libpm_u3_lama_restore_compose.a
addlib $build_dir/libpm_u3_semantic_mask.a
addlib $build_dir/libpm_runtime.a
save
end
EOF
rm -f "$bundle"
ar -M <"$mri"
ranlib "$bundle"

ptx_bytes="$(wc -c <"$build_dir/pm_u1_candidate.device_code")"
object_bytes="$(wc -c <"$build_dir/pm_u1_candidate.o")"
max_ptx="$(awk -F' = ' '$1 == "max_ptx_bytes" {print $2}' "$source_dir/resource-budget.toml")"
max_object="$(awk -F' = ' '$1 == "max_aot_object_bytes" {print $2}' "$source_dir/resource-budget.toml")"
(( ptx_bytes <= max_ptx )) || { echo "PTX exceeds resource budget" >&2; exit 4; }
(( object_bytes <= max_object )) || { echo "AOT object exceeds resource budget" >&2; exit 4; }
entry_count="$(grep -a -c '\.entry' "$build_dir/pm_u1_candidate.device_code")"
[[ "$entry_count" == "1" ]] || { echo "expected one CUDA entry point, found $entry_count" >&2; exit 4; }
launch_call_sites="$(objdump -dr "$build_dir/pm_u1_candidate.o" | grep -c 'halide_cuda_run')"
[[ "$launch_call_sites" == "1" ]] || { echo "expected one halide_cuda_run call site, found $launch_call_sites" >&2; exit 4; }
header_buffer_args="$(grep -o 'struct halide_buffer_t \*' "$build_dir/pm_u1_candidate.h" | wc -l)"
ptx_buffer_args="$(grep -a -c '\.param \.u64 \.ptr' "$build_dir/pm_u1_candidate.device_code")"
[[ "$header_buffer_args" == "16" && "$ptx_buffer_args" == "16" ]] || {
  echo "expected 16 generated/device buffer arguments, found header=$header_buffer_args PTX=$ptx_buffer_args" >&2
  exit 4
}
if grep -aq '\.shared' "$build_dir/pm_u1_candidate.device_code"; then
  echo "U1 candidate unexpectedly uses static CUDA shared memory; update the parser before changing this contract" >&2
  exit 4
fi
for declaration in \
  'constexpr int kSampleOffsets = 32;' \
  'constexpr int kColorChannels = 3;' \
  'constexpr int kParameterBranches = 64;' \
  'constexpr int kSampleSpacing = 7;' \
  'constexpr int kWarpRadius = 4;' \
  'constexpr int kMaximumHalo = 32;' \
  'constexpr int kInpaintAtlasExtent = 2048;'; do
  grep -Fq "$declaration" "$source_dir/generator/pm_generators.cpp" || {
    echo "generator resource declaration is missing: $declaration" >&2
    exit 4
  }
done
grep -aq "\.target $(manifest_value ptx_target)" "$build_dir/pm_u1_candidate.device_code" || {
  echo "generated device code does not target $(manifest_value ptx_target)" >&2
  exit 4
}

candidate_sha="$(sha256sum "$build_dir/pm_u1_candidate.o" | awk '{print $1}')"
runtime_sha="$(sha256sum "$build_dir/pm_runtime.o" | awk '{print $1}')"
device_code_sha="$(sha256sum "$build_dir/pm_u1_candidate.device_code" | awk '{print $1}')"
expected_candidate="$(manifest_value candidate_object_sha256)"
expected_runtime="$(manifest_value runtime_object_sha256)"
expected_device="$(manifest_value device_code_sha256)"
if [[ "$expected_candidate" != "pending-u1-build" ]]; then
  [[ "$candidate_sha" == "$expected_candidate" ]] || { echo "candidate object identity mismatch" >&2; exit 4; }
  [[ "$runtime_sha" == "$expected_runtime" ]] || { echo "runtime object identity mismatch" >&2; exit 4; }
  [[ "$device_code_sha" == "$expected_device" ]] || { echo "device code identity mismatch" >&2; exit 4; }
fi

for identity in \
  "pm_u3_source_build.o:source_build_object_sha256" \
  "pm_u3_source_mip.o:source_mip_object_sha256" \
  "pm_u3_source_analysis.o:source_analysis_object_sha256" \
  "pm_u3_source_preview.o:source_preview_object_sha256" \
  "pm_u3_source_preview_affine.o:source_preview_affine_object_sha256" \
  "pm_u3_ai_prepare.o:ai_prepare_object_sha256" \
  "pm_u3_ai_prepare_affine.o:ai_prepare_affine_object_sha256" \
  "pm_u3_ai_finite_copy.o:ai_finite_copy_object_sha256" \
  "pm_u3_lama_mask_prepare.o:lama_mask_prepare_object_sha256" \
  "pm_u3_ai_argmax.o:ai_argmax_object_sha256" \
  "pm_u3_mask_resample.o:mask_resample_object_sha256" \
  "pm_u3_skin_chroma_reference.o:skin_chroma_reference_object_sha256" \
  "pm_u3_skin_morphology.o:skin_morphology_object_sha256" \
  "pm_u3_stroke_raster.o:stroke_raster_object_sha256" \
  "pm_u3_lama_compose.o:lama_compose_object_sha256" \
  "pm_u3_lama_restore_compose.o:lama_restore_compose_object_sha256" \
  "pm_u3_semantic_mask.o:semantic_mask_object_sha256"; do
  artifact="${identity%%:*}"
  key="${identity#*:}"
  expected_identity="$(manifest_value "$key")"
  if [[ "$expected_identity" != "pending-u3-build" ]]; then
    verify_hash "$build_dir/$artifact" "$expected_identity"
  fi
done

cp "$halide_root/share/doc/Halide/LICENSE.txt" "$out_dir/Halide-LICENSE.txt"
cat >"$out_dir/aot-build-manifest.txt" <<EOF
schema_version=2
halide_version=$(manifest_value halide_version)
source_commit=$(manifest_value source_commit)
archive_sha256=$(manifest_value archive_sha256)
target_request=$(manifest_value target_request)
ptx_target=$(manifest_value ptx_target)
schedule_revision=$(manifest_value schedule_revision)
generator_sha256=$(manifest_value generator_sha256)
candidate_object_sha256=$candidate_sha
runtime_object_sha256=$runtime_sha
device_code_sha256=$device_code_sha
ptx_bytes=$ptx_bytes
candidate_object_bytes=$object_bytes
cuda_entry_points=$entry_count
cuda_launch_call_sites=$launch_call_sites
device_buffer_arguments=$ptx_buffer_args
samples_per_output=96
parameter_branches=64
maximum_halo_pixels=32
static_shared_memory_bytes=0
EOF

printf 'Halide U3 AOT ready: %s\n' "$out_dir"
printf 'candidate_object_sha256=%s\nruntime_object_sha256=%s\ndevice_code_sha256=%s\n' \
  "$candidate_sha" "$runtime_sha" "$device_code_sha"
