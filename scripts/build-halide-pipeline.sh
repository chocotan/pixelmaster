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

budget_value() {
  local key="$1"
  awk -F' = ' -v key="$key" '$1 == key {print $2; exit}' "$source_dir/resource-budget.toml"
}

verify_rust_limit() {
  local key="$1"
  local expected="$2"
  local actual
  actual="$(awk -v key="$key:" '$3 == key {gsub(/[_;]/, "", $6); print $6; exit}' \
    "$repo_root/src-tauri/pm-render-contract/src/lib.rs")"
  [[ "$actual" == "$expected" ]] || {
    echo "Rust limit $key=$actual differs from resource budget $expected" >&2
    exit 3
  }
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
verify_source "src-tauri/pm-halide-worker/halide/generator/warp_cache.cpp" warp_cache_sha256
verify_source "src-tauri/pm-halide-worker/halide/generator/render.cpp" render_sha256
verify_source "src-tauri/pm-halide-worker/halide/generator/tone_color.cpp" tone_color_sha256
verify_source "src-tauri/pm-halide-worker/halide/schedule/preview.h" preview_schedule_sha256
verify_source "src-tauri/pm-halide-worker/halide/schedule/export.h" export_schedule_sha256
verify_source "src-tauri/pm-halide-worker/halide/runtime/candidate_bridge.cpp" bridge_sha256
verify_source "src-tauri/pm-halide-worker/halide/runtime/source_bridge.cpp" source_bridge_sha256
verify_source "src-tauri/pm-halide-worker/halide/runtime/ai_bridge.cpp" ai_bridge_sha256
verify_source "src-tauri/pm-halide-worker/halide/tests/generator_contract.cpp" generator_contract_sha256
verify_source "src-tauri/pm-halide-worker/halide/resource-budget.toml" resource_budget_sha256
verify_source "src-tauri/pm-halide-worker/halide/CMakeLists.txt" cmake_sha256

max_generator_rss="$(budget_value max_generator_rss_bytes)"
max_generator_seconds="$(budget_value max_generator_seconds)"
max_generator_swap="$(budget_value max_generator_swap_bytes)"
max_generator_parallelism="$(budget_value max_generator_parallelism)"
max_preview_width="$(budget_value max_width)"
max_preview_height="$(budget_value max_height)"
max_preview_pixels="$(budget_value max_pixels)"
max_device_buffers="$(budget_value max_device_buffers)"
parameter_branches="$(budget_value parameter_branches)"
samples_per_output="$(budget_value samples_per_output)"
max_halo_pixels="$(budget_value max_halo_pixels)"
max_shared_memory="$(budget_value max_shared_memory_bytes)"
max_ptx="$(budget_value max_ptx_bytes)"
max_object="$(budget_value max_aot_object_bytes)"
metadata_bytes="$(budget_value metadata_bytes)"
max_render_sidecars="$(budget_value max_render_sidecars)"
max_warp_anchors="$(budget_value max_warp_anchors)"
max_curve_samples="$(budget_value max_curve_samples)"
max_color_selections="$(budget_value max_color_editor_selections)"
mask_max_pixels="$(budget_value mask_max_pixels)"
inpaint_width="$(budget_value inpaint_atlas_width)"
inpaint_height="$(budget_value inpaint_atlas_height)"
inpaint_channels="$(budget_value inpaint_atlas_channels)"
[[ "$inpaint_width" == "$inpaint_height" ]] || {
  echo "inpaint atlas width and height budgets must match the square protocol limit" >&2
  exit 3
}
[[ "$inpaint_channels" == "4" ]] || {
  echo "inpaint atlas channel budget must match the RGBA-f16 protocol contract" >&2
  exit 3
}
verify_rust_limit MAX_PREVIEW_WIDTH "$max_preview_width"
verify_rust_limit MAX_PREVIEW_HEIGHT "$max_preview_height"
verify_rust_limit MAX_PREVIEW_PIXELS "$max_preview_pixels"
verify_rust_limit MAX_RENDER_SIDECARS "$max_render_sidecars"
verify_rust_limit MAX_WARP_ANCHORS "$max_warp_anchors"
verify_rust_limit MAX_CURVE_SAMPLES "$max_curve_samples"
verify_rust_limit MAX_COLOR_EDITOR_SELECTIONS "$max_color_selections"
verify_rust_limit MAX_PREVIEW_PIXELS "$mask_max_pixels"
verify_rust_limit MAX_INPAINT_ATLAS "$inpaint_width"
verify_rust_limit MAX_RENDER_HALO "$max_halo_pixels"
(( max_warp_anchors * 4 * 4 <= metadata_bytes )) || {
  echo "warp-anchor budget exceeds the metadata-sidecar byte budget" >&2
  exit 3
}
(( max_curve_samples * 4 * 4 <= metadata_bytes )) || {
  echo "curve budget exceeds the metadata-sidecar byte budget" >&2
  exit 3
}
(( max_color_selections * 12 * 4 <= metadata_bytes )) || {
  echo "color-editor budget exceeds the metadata-sidecar byte budget" >&2
  exit 3
}
(( metadata_bytes % 4 == 0 )) || {
  echo "metadata-sidecar byte budget must contain a whole number of f32 values" >&2
  exit 3
}
metadata_f32_elements=$((metadata_bytes / 4))
grep -Fq "metadata.dim(0).set_bounds(0, $metadata_f32_elements);" \
  "$source_dir/generator/pm_generators.cpp" || {
  echo "native metadata extent differs from resource budget" >&2
  exit 3
}
grep -Fq "metadata.set_estimates({{0, $metadata_f32_elements}});" \
  "$source_dir/generator/pm_generators.cpp" || {
  echo "native metadata estimate differs from resource budget" >&2
  exit 3
}
grep -Fq "params.dim(0).set_bounds(0, $parameter_branches);" \
  "$source_dir/generator/pm_generators.cpp" || {
  echo "native parameter extent differs from resource budget" >&2
  exit 3
}
grep -Fq "params.set_estimates({{0, $parameter_branches}});" \
  "$source_dir/generator/pm_generators.cpp" || {
  echo "native parameter estimate differs from resource budget" >&2
  exit 3
}
grep -Fq "constexpr int kMaximumAnchors = $max_warp_anchors;" \
  "$source_dir/generator/warp_cache.cpp" || {
  echo "native warp-anchor limit differs from resource budget" >&2
  exit 3
}
grep -Fq "slot >= $max_render_sidecars" "$source_dir/runtime/source_bridge.cpp" || {
  echo "native sidecar-slot limit differs from resource budget" >&2
  exit 3
}
grep -Fq "expected > $mask_max_pixels" "$source_dir/runtime/source_bridge.cpp" || {
  echo "native mask-pixel limit differs from resource budget" >&2
  exit 3
}
grep -Fq "halo > $max_halo_pixels" "$source_dir/runtime/source_bridge.cpp" || {
  echo "native render-halo limit differs from resource budget" >&2
  exit 3
}
for native_preview_limit in \
  "width > $max_preview_width:4" \
  "height > $max_preview_height:4" \
  "static_cast<uint64_t>(width) * height > $max_preview_pixels:4"; do
  declaration="${native_preview_limit%:*}"
  expected_count="${native_preview_limit##*:}"
  actual_count="$(grep -Foc "$declaration" "$source_dir/runtime/source_bridge.cpp")"
  [[ "$actual_count" == "$expected_count" ]] || {
    echo "native preview limit '$declaration' occurs $actual_count times; expected $expected_count" >&2
    exit 3
  }
done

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

if [[ "${PM_HALIDE_GENERATOR_BUDGET_ATTESTED:-0}" != "1" ]]; then
  env -u PM_HALIDE_ARCHIVE \
    PM_HALIDE_ROOT="$halide_root" \
    PM_HALIDE_GENERATOR_BUDGET_OUTPUT="$out_dir/generator-budget" \
    "$repo_root/scripts/verify-halide-generator-budget.sh"
fi

build_dir="$out_dir/cmake"
cmake -G Ninja -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release \
  -DHalide_DIR="$halide_root/lib/cmake/Halide" \
  -DPM_HALIDE_TARGET="$(manifest_value target_request)"
command -v systemd-run >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1 || {
  echo "canonical Halide AOT build requires an active systemd user manager" >&2
  exit 3
}
canonical_log="$out_dir/canonical-generator-build.log"
canonical_unit="pixelmaster-halide-canonical-$$-${RANDOM}"
memory_high_bytes=$((max_generator_rss * 3 / 4))
systemd-run --user --wait --pipe --collect --unit="$canonical_unit" \
  -p MemoryAccounting=yes \
  -p MemoryHigh="$memory_high_bytes" \
  -p MemoryMax="$max_generator_rss" \
  -p MemorySwapMax="$max_generator_swap" \
  -p OOMPolicy=stop \
  -p RuntimeMaxSec="${max_generator_seconds}s" \
  /usr/bin/cmake --build "$build_dir" --target pm_u1_artifacts \
  -j "$max_generator_parallelism" 2>&1 | tee "$canonical_log"
grep -Fq 'Finished with result: success' "$canonical_log" || {
  echo "canonical Halide AOT build lacks a successful bounded cgroup attestation" >&2
  exit 4
}
canonical_runtime="$(sed -n 's/^[[:space:]]*Service runtime: //p' "$canonical_log" | head -1)"
canonical_memory_peak="$(sed -n 's/^[[:space:]]*Memory peak: //p' "$canonical_log" | head -1)"
[[ -n "$canonical_runtime" && -n "$canonical_memory_peak" ]] || {
  echo "canonical Halide AOT build report lacks runtime or memory evidence" >&2
  exit 4
}
ctest --test-dir "$build_dir" --output-on-failure

aot_object_identities=(
  "pm_u3_source_build.o:source_build_object_sha256"
  "pm_u3_source_mip.o:source_mip_object_sha256"
  "pm_u3_source_analysis.o:source_analysis_object_sha256"
  "pm_u3_source_preview.o:source_preview_object_sha256"
  "pm_u3_source_preview_affine.o:source_preview_affine_object_sha256"
  "pm_u3_ai_prepare.o:ai_prepare_object_sha256"
  "pm_u3_ai_prepare_affine.o:ai_prepare_affine_object_sha256"
  "pm_u3_ai_finite_copy.o:ai_finite_copy_object_sha256"
  "pm_u3_lama_mask_prepare.o:lama_mask_prepare_object_sha256"
  "pm_u3_ai_argmax.o:ai_argmax_object_sha256"
  "pm_u3_mask_resample.o:mask_resample_object_sha256"
  "pm_u3_skin_chroma_reference.o:skin_chroma_reference_object_sha256"
  "pm_u3_skin_morphology.o:skin_morphology_object_sha256"
  "pm_u3_stroke_raster.o:stroke_raster_object_sha256"
  "pm_u3_lama_compose.o:lama_compose_object_sha256"
  "pm_u3_lama_restore_compose.o:lama_restore_compose_object_sha256"
  "pm_u3_semantic_mask.o:semantic_mask_object_sha256"
  "pm_u4_warp_build.o:warp_build_object_sha256"
  "pm_u4_byte_sidecar_cache.o:byte_sidecar_cache_object_sha256"
  "pm_u4_float_sidecar_cache.o:float_sidecar_cache_object_sha256"
  "pm_u4_mask_cache.o:mask_cache_object_sha256"
  "pm_u4_render_geometry.o:render_geometry_object_sha256"
  "pm_u5_render_preview.o:tone_color_preview_object_sha256"
  "pm_u5_render_export.o:tone_color_export_object_sha256"
)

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
  "$build_dir/pm_u5_render_preview.h" \
  "$build_dir/pm_u5_render_preview.device_code" \
  "$build_dir/pm_u5_render_export.h" \
  "$build_dir/pm_u5_render_export.device_code" \
  "$build_dir/pm_u3_generator_contract"; do
  [[ -f "$artifact" ]] || { echo "missing generated AOT artifact: $artifact" >&2; exit 4; }
done
for identity in "${aot_object_identities[@]}"; do
  artifact="${identity%%:*}"
  [[ -f "$build_dir/$artifact" ]] || {
    echo "missing generated AOT artifact: $build_dir/$artifact" >&2
    exit 4
  }
done
if ! diff -u \
  <(printf '%s\n' pm_u1_candidate.o "${aot_object_identities[@]%%:*}" | sort) \
  <(find "$build_dir" -maxdepth 1 -type f -name 'pm_u*.o' -printf '%f\n' | sort); then
  echo "generated AOT object set differs from the manifest-backed allowlist" >&2
  exit 4
fi

bundle="$build_dir/libpm_halide_u1.a"
mri="$build_dir/pm_halide_u1.mri"
cat >"$mri" <<EOF
create $bundle
addlib $build_dir/libpm_candidate_bridge.a
addlib $build_dir/libpm_source_bridge.a
addlib $build_dir/libpm_ai_bridge.a
addlib $build_dir/libpm_u1_candidate.a
EOF
for identity in "${aot_object_identities[@]}"; do
  artifact="${identity%%:*}"
  printf 'addlib %s/lib%s.a\n' "$build_dir" "${artifact%.o}" >>"$mri"
done
cat >>"$mri" <<EOF
addlib $build_dir/libpm_runtime.a
save
end
EOF
rm -f "$bundle"
ar -M <"$mri"
ranlib "$bundle"

expected_bundle_members=(
  candidate_bridge.cpp.o
  source_bridge.cpp.o
  ai_bridge.cpp.o
  pm_u1_candidate.o
  "${aot_object_identities[@]%%:*}"
  pm_runtime.o
)
mapfile -t duplicate_bundle_members < <(ar t "$bundle" | sort | uniq -d)
if (( ${#duplicate_bundle_members[@]} != 0 )); then
  printf 'duplicate AOT bundle member: %s\n' "${duplicate_bundle_members[@]}" >&2
  exit 4
fi
if ! diff -u \
  <(printf '%s\n' "${expected_bundle_members[@]}" | sort) \
  <(ar t "$bundle" | sort); then
  echo "AOT bundle member set differs from the manifest-backed allowlist" >&2
  exit 4
fi

ptx_bytes="$(wc -c <"$build_dir/pm_u1_candidate.device_code")"
object_bytes="$(wc -c <"$build_dir/pm_u1_candidate.o")"
(( ptx_bytes <= max_ptx )) || { echo "PTX exceeds resource budget" >&2; exit 4; }
for artifact in pm_u1_candidate.o "${aot_object_identities[@]%%:*}"; do
  artifact_bytes="$(wc -c <"$build_dir/$artifact")"
  (( artifact_bytes <= max_object )) || {
    echo "AOT object $artifact exceeds resource budget: $artifact_bytes > $max_object" >&2
    exit 4
  }
done
entry_count="$(grep -a -c '\.entry' "$build_dir/pm_u1_candidate.device_code")"
[[ "$entry_count" == "1" ]] || { echo "expected one CUDA entry point, found $entry_count" >&2; exit 4; }
launch_call_sites="$(objdump -dr "$build_dir/pm_u1_candidate.o" | grep -c 'halide_cuda_run')"
[[ "$launch_call_sites" == "1" ]] || { echo "expected one halide_cuda_run call site, found $launch_call_sites" >&2; exit 4; }
tone_color_launch_call_sites=0
u5_max_ptx_bytes=0
u5_max_device_buffer_arguments=0
for mode in preview export; do
  u5_object="$build_dir/pm_u5_render_${mode}.o"
  u5_header="$build_dir/pm_u5_render_${mode}.h"
  u5_device_code="$build_dir/pm_u5_render_${mode}.device_code"
  u5_launch_calls="$(objdump -dr "$u5_object" | grep -c 'halide_cuda_run')"
  [[ "$u5_launch_calls" == "1" ]] || {
    echo "expected one U5 $mode launch call site, found $u5_launch_calls" >&2
    exit 4
  }
  tone_color_launch_call_sites=$((tone_color_launch_call_sites + u5_launch_calls))
  u5_entries="$(grep -a -c '\.entry' "$u5_device_code")"
  [[ "$u5_entries" == "1" ]] || {
    echo "expected one U5 $mode CUDA entry point, found $u5_entries" >&2
    exit 4
  }
  u5_header_buffers="$(grep -o 'struct halide_buffer_t \*' "$u5_header" | wc -l)"
  u5_ptx_buffers="$(grep -a -c '\.param \.u64 \.ptr' "$u5_device_code")"
  [[ "$u5_header_buffers" == "$u5_ptx_buffers" ]] || {
    echo "U5 $mode header/device buffer argument mismatch" >&2
    exit 4
  }
  (( u5_ptx_buffers <= max_device_buffers )) || {
    echo "U5 $mode device buffers exceed resource budget" >&2
    exit 4
  }
  u5_ptx_size="$(wc -c <"$u5_device_code")"
  (( u5_ptx_size <= max_ptx )) || {
    echo "U5 $mode PTX exceeds resource budget" >&2
    exit 4
  }
  if grep -aq '\.shared' "$u5_device_code"; then
    echo "U5 $mode unexpectedly uses static CUDA shared memory" >&2
    exit 4
  fi
  (( u5_ptx_size > u5_max_ptx_bytes )) && u5_max_ptx_bytes="$u5_ptx_size"
  (( u5_ptx_buffers > u5_max_device_buffer_arguments )) && \
    u5_max_device_buffer_arguments="$u5_ptx_buffers"
done
[[ "$tone_color_launch_call_sites" == "2" ]] || {
  echo "expected exactly two U5 schedule variants" >&2
  exit 4
}
header_buffer_args="$(grep -o 'struct halide_buffer_t \*' "$build_dir/pm_u1_candidate.h" | wc -l)"
ptx_buffer_args="$(grep -a -c '\.param \.u64 \.ptr' "$build_dir/pm_u1_candidate.device_code")"
[[ "$header_buffer_args" == "$ptx_buffer_args" ]] || {
  echo "generated header/device buffer argument mismatch: header=$header_buffer_args PTX=$ptx_buffer_args" >&2
  exit 4
}
(( ptx_buffer_args <= max_device_buffers )) || {
  echo "device buffer arguments exceed resource budget: $ptx_buffer_args > $max_device_buffers" >&2
  exit 4
}
if grep -aq '\.shared' "$build_dir/pm_u1_candidate.device_code"; then
  echo "U1 candidate unexpectedly uses static CUDA shared memory; update the parser before changing this contract" >&2
  exit 4
fi
sample_offsets="$(awk '$1 == "constexpr" && $2 == "int" && $3 == "kSampleOffsets" {gsub(/;/, "", $5); print $5; exit}' "$source_dir/generator/pm_generators.cpp")"
color_channels="$(awk '$1 == "constexpr" && $2 == "int" && $3 == "kColorChannels" {gsub(/;/, "", $5); print $5; exit}' "$source_dir/generator/pm_generators.cpp")"
[[ "$sample_offsets" =~ ^[0-9]+$ && "$color_channels" =~ ^[0-9]+$ ]] || {
  echo "failed to parse native sample-count declarations" >&2
  exit 4
}
(( sample_offsets * color_channels == samples_per_output )) || {
  echo "native samples per output differ from resource budget" >&2
  exit 4
}
for declaration in \
  "constexpr int kParameterBranches = $parameter_branches;" \
  'constexpr int kSampleSpacing = 7;' \
  'constexpr int kWarpRadius = 4;' \
  "constexpr int kMaximumHalo = $max_halo_pixels;" \
  "constexpr int kInpaintAtlasExtent = $inpaint_width;"; do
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
u5_preview_device_code_sha256=$(sha256sum "$build_dir/pm_u5_render_preview.device_code" | awk '{print $1}')
u5_export_device_code_sha256=$(sha256sum "$build_dir/pm_u5_render_export.device_code" | awk '{print $1}')
expected_candidate="$(manifest_value candidate_object_sha256)"
expected_runtime="$(manifest_value runtime_object_sha256)"
expected_device="$(manifest_value device_code_sha256)"
if [[ "$expected_candidate" != "pending-u1-build" ]]; then
  [[ "$candidate_sha" == "$expected_candidate" ]] || { echo "candidate object identity mismatch" >&2; exit 4; }
  [[ "$runtime_sha" == "$expected_runtime" ]] || { echo "runtime object identity mismatch" >&2; exit 4; }
  [[ "$device_code_sha" == "$expected_device" ]] || { echo "device code identity mismatch" >&2; exit 4; }
  [[ "$u5_preview_device_code_sha256" == "$(manifest_value tone_color_preview_device_code_sha256)" ]] || {
    echo "U5 preview device-code identity mismatch" >&2; exit 4;
  }
  [[ "$u5_export_device_code_sha256" == "$(manifest_value tone_color_export_device_code_sha256)" ]] || {
    echo "U5 export device-code identity mismatch" >&2; exit 4;
  }
fi

for identity in "${aot_object_identities[@]}"; do
  artifact="${identity%%:*}"
  key="${identity#*:}"
  expected_identity="$(manifest_value "$key")"
  if [[ "$expected_identity" != "pending-u3-build" && "$expected_identity" != "pending-u4-build" ]]; then
    verify_hash "$build_dir/$artifact" "$expected_identity"
  fi
done

cp "$halide_root/share/doc/Halide/LICENSE.txt" "$out_dir/Halide-LICENSE.txt"
cat >"$out_dir/aot-build-manifest.txt" <<EOF
schema_version=5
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
u5_schedule_variants=2
u5_parameter_launch_call_sites_per_request=1
u5_preview_launch_call_sites=1
u5_export_launch_call_sites=1
u5_max_ptx_bytes=$u5_max_ptx_bytes
u5_max_device_buffer_arguments=$u5_max_device_buffer_arguments
u5_preview_device_code_sha256=$u5_preview_device_code_sha256
u5_export_device_code_sha256=$u5_export_device_code_sha256
max_generator_rss_bytes=$max_generator_rss
max_generator_seconds=$max_generator_seconds
max_generator_swap_bytes=$max_generator_swap
max_generator_parallelism=$max_generator_parallelism
device_buffer_arguments=$ptx_buffer_args
maximum_device_buffer_arguments=$max_device_buffers
samples_per_output=$samples_per_output
parameter_branches=$parameter_branches
maximum_halo_pixels=$max_halo_pixels
static_shared_memory_bytes=0
maximum_shared_memory_bytes=$max_shared_memory
maximum_ptx_bytes=$max_ptx
maximum_aot_object_bytes=$max_object
EOF
cat >"$out_dir/aot-build-attestation.txt" <<EOF
schema_version=1
canonical_generator_runtime=$canonical_runtime
canonical_generator_memory_peak=$canonical_memory_peak
memory_high_bytes=$memory_high_bytes
memory_max_bytes=$max_generator_rss
memory_swap_max_bytes=$max_generator_swap
runtime_max_seconds=$max_generator_seconds
parallelism=$max_generator_parallelism
EOF
for identity in "${aot_object_identities[@]}"; do
  artifact="${identity%%:*}"
  key="${identity#*:}"
  printf '%s=%s\n' "$key" "$(sha256sum "$build_dir/$artifact" | awk '{print $1}')" \
    >>"$out_dir/aot-build-manifest.txt"
done

printf 'Halide U5 AOT ready: %s\n' "$out_dir"
printf 'candidate_object_sha256=%s\nruntime_object_sha256=%s\ndevice_code_sha256=%s\n' \
  "$candidate_sha" "$runtime_sha" "$device_code_sha"
