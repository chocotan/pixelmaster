#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
manifest="$repo_root/rust/pm-halide-worker/halide/aot-manifest.toml"
source_dir="$repo_root/rust/pm-halide-worker/halide"
out_dir="$PM_BUILD_ROOT/authorities/halide-u1"
verify_inputs_only=false

while (( $# > 0 )); do
  case "$1" in
    --out)
      out_dir="${2:?missing value after --out}"
      shift 2
      ;;
    --verify-inputs-only)
      verify_inputs_only=true
      shift
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done
out_dir="$(pm_require_mutable_project_path PM_HALIDE_U1_OUTPUT "$out_dir")"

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
    "$repo_root/rust/pm-render-contract/src/lib.rs")"
  [[ "$actual" == "$expected" ]] || {
    echo "Rust limit $key=$actual differs from resource budget $expected" >&2
    exit 3
  }
}

verify_hash() {
  local path="$1"
  local _expected="$2"
  [[ -f "$path" ]] || { echo "required Halide file is missing: $path" >&2; exit 3; }
}

verify_source() {
  local relative="$1"
  local key="$2"
  verify_hash "$repo_root/$relative" "$(manifest_value "$key")"
}

max_ptx_device_buffers() {
  python3 - "$1" <<'PY'
import re
import sys
text = open(sys.argv[1], errors="ignore").read()
counts = [match.group(1).count(".param .u64 .ptr")
          for match in re.finditer(r"\.entry\s+[^\s(]+\s*\((.*?)\)", text, re.S)]
print(max(counts, default=0))
PY
}

validate_shared_memory_usage() {
  local actual="$1"
  local expected="$2"
  local maximum="$3"
  [[ "$actual" =~ ^[0-9]+$ ]] || return 1
  (( actual == expected && actual <= maximum ))
}

probe_generated_shared_memory() {
  local mode="$1"
  local tile_width="$2"
  local tile_height="$3"
  local function="pm_u5_render_${mode}"
  [[ "$mode" == prepare_portraiture ]] && function=pm_u5_prepare_portraiture
  local generated="$build_dir/${function}.halide_generated.cpp"
  local probe_dir="$out_dir/shared-memory-probe/$mode"
  local compiler="${CXX:-c++}"
  local probe_flags=()
  [[ "$mode" == prepare_portraiture ]] && probe_flags+=(-DPM_SHARED_PROBE_PREPARE)
  [[ "$mode" == prepared_* ]] && probe_flags+=(-DPM_SHARED_PROBE_PREPARED)
  [[ "$mode" == prepared_hdr ]] && probe_flags+=(-DPM_SHARED_PROBE_FLOAT)
  local output
  local actual

  [[ -f "$generated" ]] || {
    echo "missing generated U5 $mode C host stub" >&2
    return 1
  }
  mkdir -p "$probe_dir"
  cp "$generated" "$probe_dir/generated.cpp"
  sed -i 's/halide_cuda_run/pm_probe_cuda_run/g' "$probe_dir/generated.cpp"
  if grep -q 'halide_cuda_run' "$probe_dir/generated.cpp"; then
    echo "failed to replace U5 $mode CUDA launch for shared-memory probe" >&2
    return 1
  fi

  "$compiler" -std=c++17 -O2 -I"$halide_root/include" \
    -c "$probe_dir/generated.cpp" -o "$probe_dir/generated.o"
  "$compiler" -std=c++17 -O2 -I"$halide_root/include" \
    -DPM_HALIDE_SHARED_MEMORY_PROBE \
    -DPM_SHARED_PROBE_FUNCTION="$function" "${probe_flags[@]}" \
    -DPM_SHARED_PROBE_TILE_WIDTH="$tile_width" \
    -DPM_SHARED_PROBE_TILE_HEIGHT="$tile_height" \
    -c "$source_dir/tests/generator_contract.cpp" -o "$probe_dir/probe.o"
  "$compiler" "$probe_dir/generated.o" "$probe_dir/probe.o" \
    "$build_dir/pm_runtime.o" -ldl -lpthread -lm -o "$probe_dir/probe"
  output="$("$probe_dir/probe")"
  printf '%s\n' "$output" >"$probe_dir/report.txt"
  actual="$(awk -F= '$1 ~ /shared_mem_bytes$/ {print $2; exit}' \
    "$probe_dir/report.txt")"
  max_block_threads_actual="$(awk -F= '$1 == "max_block_threads" {print $2; exit}' \
    "$probe_dir/report.txt")"
  launch_count="$(awk -F= '$1 == "launch_count" {print $2; exit}' \
    "$probe_dir/report.txt")"
  [[ "$actual" =~ ^[0-9]+$ && "$max_block_threads_actual" =~ ^[0-9]+$ &&
     "$launch_count" =~ ^[0-9]+$ ]] || {
    echo "failed to parse generated U5 $mode launch-resource probe" >&2
    return 1
  }
  (( launch_count >= 1 && max_block_threads_actual >= 1 &&
     max_block_threads_actual <= max_block_threads )) || {
    echo "generated U5 $mode exceeds the CUDA block-thread budget: actual=$max_block_threads_actual maximum=$max_block_threads launches=$launch_count" >&2
    return 1
  }
  printf '%s\n' "$actual"
}

mkdir -p "$out_dir"
out_dir="$(realpath "$out_dir")"
# Never let a failed rebuild leave a previous manifest/archive looking current.
rm -f "$out_dir/aot-build-manifest.txt" "$out_dir/aot-build-attestation.txt" \
  "$out_dir/Halide-LICENSE.txt" "$out_dir/canonical-generator-build.log"
rm -rf "$out_dir/cmake" "$out_dir/generator-budget" "$out_dir/shared-memory-probe"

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

verify_source "rust/pm-halide-worker/halide/generator/pm_generators.cpp" generator_sha256
verify_source "rust/pm-halide-worker/halide/generator/source_cache.cpp" source_cache_sha256
verify_source "rust/pm-halide-worker/halide/generator/ai_host.cpp" ai_host_sha256
verify_source "rust/pm-halide-worker/halide/generator/remove_cache.cpp" remove_cache_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/remove.h" graph_remove_sha256
verify_source "rust/pm-halide-worker/halide/generator/custom_mask.cpp" custom_mask_generator_sha256
verify_source "rust/pm-halide-worker/halide/generator/denoise_cache.cpp" denoise_generator_sha256
verify_source "rust/pm-halide-worker/halide/runtime/denoise_bridge.cpp" denoise_bridge_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/custom_mask.h" custom_mask_graph_sha256
verify_source "rust/pm-halide-worker/halide/runtime/custom_mask_bridge.h" custom_mask_bridge_sha256
verify_source "rust/pm-halide-worker/halide/tests/custom_mask_contract.cpp" custom_mask_contract_sha256
verify_source "rust/pm-halide-worker/halide/generator/warp_cache.cpp" warp_cache_sha256
verify_source "rust/pm-halide-worker/halide/generator/render.cpp" render_sha256
verify_source "rust/pm-halide-worker/halide/generator/tone_color.cpp" tone_color_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/common.h" graph_common_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/detail.h" graph_detail_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/portrait.h" graph_portrait_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/portraiture_cpu.h" graph_portraiture_cpu_sha256
verify_source "rust/pm-halide-worker/halide/tests/portraiture_cpu_contract.cpp" portraiture_cpu_contract_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/bright_eye.h" graph_bright_eye_sha256
verify_source "rust/pm-halide-worker/halide/tests/bright_eye_contract.cpp" bright_eye_contract_sha256
verify_source "rust/pm-halide-worker/halide/tests/source_half_contract.cpp" source_half_contract_sha256
verify_source "rust/pm-halide-worker/halide/tests/prepared_portraiture_contract.cpp" prepared_portraiture_contract_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/moisturizing.h" graph_moisturizing_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/hlfreq.h" graph_hlfreq_sha256
verify_source "rust/pm-halide-worker/halide/tests/moisturizing_contract.cpp" moisturizing_contract_sha256
verify_source "rust/pm-halide-worker/halide/tests/hlfreq_contract.cpp" hlfreq_contract_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/skin_whiten.h" graph_skin_whiten_sha256
verify_source "rust/pm-halide-worker/halide/tests/skin_whiten_contract.cpp" skin_whiten_contract_sha256
verify_source "rust/pm-halide-worker/halide/assets/pixcake/skin-whiten.rgb" skin_whiten_lut_sha256
verify_source "rust/pm-halide-worker/halide/assets/pixcake/skin-ruddy.rgb" skin_ruddy_lut_sha256
verify_source "rust/pm-halide-worker/halide/assets/pixcake/skin-cold.rgb" skin_cold_lut_sha256
verify_source "rust/pm-halide-worker/halide/assets/pixcake/skin-warm.rgb" skin_warm_lut_sha256
verify_source "rust/pm-halide-worker/halide/assets/pixcake/skin-tint-green.rgb" skin_tint_green_lut_sha256
verify_source "rust/pm-halide-worker/halide/assets/pixcake/skin-tint-magenta.rgb" skin_tint_magenta_lut_sha256
verify_source "rust/pm-halide-worker/halide/tests/skin_temperature_contract.cpp" skin_temperature_contract_sha256
verify_source "rust/pm-halide-worker/halide/tests/skin_color_contract.cpp" skin_color_contract_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/teeth_whiten.h" graph_teeth_whiten_sha256
verify_source "rust/pm-halide-worker/halide/tests/teeth_whiten_contract.cpp" teeth_whiten_contract_sha256
verify_source "rust/pm-halide-worker/halide/assets/pixcake/teeth-whiten.rgb" teeth_whiten_lut_sha256
verify_source "rust/pm-halide-worker/halide/assets/pixcake/teeth-bright.rgb" teeth_bright_lut_sha256
verify_source "rust/pm-halide-worker/halide/generator/graph/composition.h" graph_composition_sha256
verify_source "rust/pm-halide-worker/halide/upstream-sources.toml" upstream_sources_sha256
verify_source "scripts/verify-halide-upstream-sources.py" upstream_verifier_sha256
verify_source "rust/pm-halide-worker/halide/schedule/preview.h" preview_schedule_sha256
verify_source "rust/pm-halide-worker/halide/schedule/export.h" export_schedule_sha256
verify_source "rust/pm-halide-worker/halide/runtime/candidate_bridge.cpp" bridge_sha256
verify_source "rust/pm-halide-worker/halide/runtime/source_bridge.cpp" source_bridge_sha256
verify_source "rust/pm-halide-worker/halide/runtime/ai_bridge.cpp" ai_bridge_sha256
verify_source "rust/pm-halide-worker/halide/tests/generator_contract.cpp" generator_contract_sha256
verify_source "rust/pm-halide-worker/halide/tests/lightcraft_color_contract.cpp" lightcraft_color_contract_sha256
verify_source "rust/pm-halide-worker/halide/resource-budget.toml" resource_budget_sha256
verify_source "rust/pm-halide-worker/halide/CMakeLists.txt" cmake_sha256
verify_source "rust/pm-halide-worker/halide/runtime/cuda_native.cpp" cuda_native_bridge_sha256
verify_source "rust/pm-halide-worker/halide/runtime/cuda_native.h" cuda_native_header_sha256
verify_source "rust/pm-halide-worker/halide/tests/runtime_native_contract.cpp" cuda_native_contract_sha256
verify_source "scripts/build-halide-cuda-native.py" cuda_native_builder_sha256
# Portable input validation explicitly skips CUDA tools; portable outputs never link native code.
if [[ "${PM_HALIDE_INPUT_BACKEND:-cuda}" == cuda ]]; then
  python3 "$repo_root/scripts/build-halide-cuda-native.py" --verify-tools-only
fi

command -v python3 >/dev/null 2>&1 || {
  echo "Halide upstream provenance validation requires python3" >&2
  exit 3
}
provenance_args=(
  --ledger "$source_dir/upstream-sources.toml"
  --manifest "$manifest"
  --project-root "$repo_root"
)
provenance_source_tree_verified=false
if [[ -n "${PM_HALIDE_SOURCE_ROOT:-}" ]]; then
  provenance_args+=(--source-root "$PM_HALIDE_SOURCE_ROOT")
  provenance_source_tree_verified=true
fi
python3 "$repo_root/scripts/verify-halide-upstream-sources.py" "${provenance_args[@]}"

if [[ "$verify_inputs_only" == true ]]; then
  printf 'Halide build inputs verified: backend source graph and official toolchain\n'
  exit 0
fi

max_generator_rss="$(budget_value max_generator_rss_bytes)"
max_generator_seconds="$(budget_value max_generator_seconds)"
max_generator_swap="$(budget_value max_generator_swap_bytes)"
max_generator_parallelism="$(budget_value max_generator_parallelism)"
max_preview_width="$(budget_value max_width)"
max_preview_height="$(budget_value max_height)"
max_preview_pixels="$(budget_value max_pixels)"
max_device_buffers="$(budget_value max_device_buffers)"
parameter_branches="$(budget_value parameter_branches)"
render_parameter_floats="$(budget_value render_parameter_floats)"
tone_parameter_floats="$(budget_value tone_parameter_floats)"
samples_per_output="$(budget_value samples_per_output)"
max_halo_pixels="$(budget_value max_halo_pixels)"
warp_halo_pixels="$(budget_value warp_halo_pixels)"
guide_width="$(budget_value max_guide_width)"
guide_height="$(budget_value max_guide_height)"
guide_channels="$(budget_value guide_channels)"
guide_support_radius="$(budget_value guide_support_radius)"
max_shared_memory="$(budget_value max_shared_memory_bytes)"
max_block_threads="$(budget_value max_block_threads)"
expected_local_depot_bytes="$(budget_value expected_local_depot_bytes)"
max_local_depot_bytes="$(budget_value max_local_depot_bytes)"
detail_shared_radius="$(awk -F'[{}, ]+' \
  '/^inline constexpr NeighborhoodSupport kSharedSourceSupport/ {print $5; exit}' \
  "$source_dir/generator/graph/detail.h")"
[[ "$detail_shared_radius" =~ ^[0-9]+$ ]] || {
  echo "failed to parse the U8 shared-source tile radius" >&2
  exit 3
}
(( detail_shared_radius <= max_halo_pixels )) || {
  echo "U8 shared-source tile radius exceeds the pipeline halo budget" >&2
  exit 3
}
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
verify_rust_limit MAX_SOURCE_PIXELS "$mask_max_pixels"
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
grep -Fq "const uint64_t pixels = static_cast<uint64_t>(width) * height;" \
  "$source_dir/runtime/source_bridge.cpp" || {
  echo "native local-tone mask pixel arithmetic differs from resource budget" >&2
  exit 3
}
grep -Fq "pixels > $mask_max_pixels" "$source_dir/runtime/source_bridge.cpp" || {
  echo "native local-tone mask pixel limit differs from resource budget" >&2
  exit 3
}
grep -Fq 'channels != kLocalToneChannels' "$source_dir/runtime/source_bridge.cpp" || {
  echo "native local-tone channel contract differs from the 1/20/48/68-channel ABI" >&2
  exit 3
}
grep -Fq 'const uint64_t expected = pixels * channels;' \
  "$source_dir/runtime/source_bridge.cpp" || {
  echo "native local-tone byte arithmetic is not sequenced after its pixel cap" >&2
  exit 3
}
grep -Fq "halo > $max_halo_pixels" "$source_dir/runtime/source_bridge.cpp" || {
  echo "native render-halo limit differs from resource budget" >&2
  exit 3
}
grep -Fq "inline constexpr int kMaximumPipelineHalo = $max_halo_pixels;" \
  "$source_dir/generator/graph/detail.h" || {
  echo "detail graph maximum halo differs from the resource budget" >&2
  exit 3
}
grep -Fq "inline constexpr int kRenderParameterFloats = $tone_parameter_floats;" \
  "$source_dir/generator/graph/common.h" || {
  echo "render parameter extent differs from the resource budget" >&2
  exit 3
}
grep -Fq "parameter_count != $render_parameter_floats" \
  "$source_dir/runtime/source_bridge.cpp" || {
  echo "native render parameter extent differs from the resource budget" >&2
  exit 3
}
for declaration in \
  "inline constexpr int kDetailGuideMaxExtent = $guide_width;" \
  "inline constexpr int kDetailGuideChannels = $guide_channels;" \
  "inline constexpr NeighborhoodSupport kDehazeGuideSupport{$guide_support_radius, $guide_support_radius, true};"; do
  grep -Fq "$declaration" "$source_dir/generator/graph/detail.h" || {
    echo "detail guide declaration differs from the resource budget: $declaration" >&2
    exit 3
  }
done
[[ "$guide_width" == "$guide_height" ]] || {
  echo "detail guide width and height budgets must match" >&2
  exit 3
}
grep -Fq "guide_source->width() > $guide_width ||" \
  "$source_dir/runtime/source_bridge.cpp" || {
  echo "source cache guide width differs from the resource budget" >&2
  exit 3
}
grep -Fq "guide_source->height() > $guide_height" \
  "$source_dir/runtime/source_bridge.cpp" || {
  echo "source cache guide height differs from the resource budget" >&2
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
  rust/pm-halide-worker/halide/runtime/source_bridge.cpp; then
  echo "source cache must not retain the consumed RGBA-f16 input buffer" >&2
  exit 3
fi
grep -Fq 'auto source_bits = Buffer<uint16_t>::make_interleaved' \
  rust/pm-halide-worker/halide/runtime/source_bridge.cpp || {
  echo "source cache build is missing its scoped RGBA-f16 input" >&2
  exit 3
}

if [[ "${PM_HALIDE_VERIFY_GENERATOR_BUDGET:-0}" == "1" ]]; then
  env -u PM_HALIDE_ARCHIVE \
    PM_HALIDE_ROOT="$halide_root" \
    PM_HALIDE_GENERATOR_BUDGET_OUTPUT="$out_dir/generator-budget" \
    "$repo_root/scripts/verify-halide-generator-budget.sh"
fi

build_dir="$out_dir/cmake"
build_jobs="${PM_HALIDE_BUILD_JOBS:-$max_generator_parallelism}"
(( build_jobs >= 1 )) || build_jobs=4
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
# Scale the aggregate build cgroup ceiling by active build jobs so parallel
# generator compilation keeps its per-generator RSS envelope without stalling.
memory_high_bytes=$((max_generator_rss * build_jobs))
systemd-run --user --wait --pipe --collect --unit="$canonical_unit" \
  -p MemoryAccounting=yes \
  -p MemoryHigh="$memory_high_bytes" \
  -p MemoryMax="$memory_high_bytes" \
  -p MemorySwapMax="$max_generator_swap" \
  -p OOMPolicy=stop \
  -p RuntimeMaxSec="${max_generator_seconds}s" \
  /usr/bin/cmake --build "$build_dir" --target pm_u1_artifacts \
  -j "$build_jobs" 2>&1 | tee "$canonical_log"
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
  "pm_denoise_prepare.o:denoise_prepare_object_sha256"
  "pm_denoise_gain.o:denoise_gain_object_sha256"
  "pm_denoise_finish.o:denoise_finish_object_sha256"
  "pm_denoise_accumulate.o:denoise_accumulate_object_sha256"
  "pm_denoise_develop.o:denoise_develop_object_sha256"
  "pm_denoise_blend.o:denoise_blend_object_sha256"
  "pm_custom_mask_raster.o:custom_mask_raster_object_sha256"
  "pm_custom_mask_overlay.o:custom_mask_overlay_object_sha256"
  "pm_u3_source_build.o:source_build_object_sha256"
  "pm_u3_source_mip.o:source_mip_object_sha256"
  "pm_u6_detail_guide.o:detail_guide_object_sha256"
  "pm_u6_inpaint_lookup.o:inpaint_lookup_object_sha256"
  "pm_remove_patch.o:remove_patch_object_sha256"
  "pm_remove_scores.o:remove_scores_object_sha256"
  "pm_remove_preview.o:remove_preview_object_sha256"
  "pm_remove_eye.o:remove_eye_object_sha256"
  "pm_remove_dust.o:remove_dust_object_sha256"
  "pm_remove_visualize.o:remove_visualize_object_sha256"
  "pm_u3_source_analysis.o:source_analysis_object_sha256"
  "pm_u8_tone_statistics.o:tone_statistics_object_sha256"
  "pm_u8_source_rgb_statistics.o:source_rgb_statistics_object_sha256"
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
  "pm_u5_render_hdr.o:tone_color_hdr_object_sha256"
  "pm_u5_render_pixcake_preview.o:tone_color_pixcake_preview_object_sha256"
  "pm_u5_render_pixcake_export.o:tone_color_pixcake_export_object_sha256"
  "pm_u5_render_pixcake_hdr.o:tone_color_pixcake_hdr_object_sha256"
  "pm_u5_prepare_portraiture.o:prepare_portraiture_object_sha256"
  "pm_u5_render_prepared_export.o:prepared_export_object_sha256"
  "pm_u5_render_prepared_hdr.o:prepared_hdr_object_sha256"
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
  "$build_dir/pm_u5_render_preview.halide_generated.cpp" \
  "$build_dir/pm_u5_render_preview.device_code" \
  "$build_dir/pm_u5_render_export.h" \
  "$build_dir/pm_u5_render_export.halide_generated.cpp" \
  "$build_dir/pm_u5_render_export.device_code" \
  "$build_dir/pm_u5_render_hdr.h" \
  "$build_dir/pm_u5_render_hdr.halide_generated.cpp" \
  "$build_dir/pm_u5_render_hdr.device_code" \
  "$build_dir/pm_u5_render_pixcake_preview.h" \
  "$build_dir/pm_u5_render_pixcake_preview.device_code" \
  "$build_dir/pm_u5_render_pixcake_export.h" \
  "$build_dir/pm_u5_render_pixcake_export.device_code" \
  "$build_dir/pm_u5_render_pixcake_hdr.h" \
  "$build_dir/pm_u5_render_pixcake_hdr.device_code" \
  "$build_dir/pm_u5_prepare_portraiture.h" \
  "$build_dir/pm_u5_prepare_portraiture.device_code" \
  "$build_dir/pm_u5_render_prepared_export.h" \
  "$build_dir/pm_u5_render_prepared_export.device_code" \
  "$build_dir/pm_u5_render_prepared_hdr.h" \
  "$build_dir/pm_u5_render_prepared_hdr.device_code" \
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
  <(find "$build_dir" -maxdepth 1 -type f \( -name 'pm_u*.o' -o -name 'pm_remove*.o' -o -name 'pm_custom_mask*.o' -o -name 'pm_denoise*.o' \) -printf '%f\n' | sort); then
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
  denoise_bridge.cpp.o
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
linked_archive_sha256="$(sha256sum "$bundle" | awk '{print $1}')"
# Verify the unchanged original AOT set before adding the two new source-built members.
verify_hash "$bundle" "$(manifest_value original_archive_sha256)"
original_linked_archive_sha256="$linked_archive_sha256"
python3 "$repo_root/scripts/build-halide-cuda-native.py" --verify-only \
  --ptx "$build_dir/pm_u5_render_pixcake_preview.device_code" \
  --ptx "$build_dir/pm_u5_prepare_portraiture.device_code" \
  --ptx "$build_dir/pm_u5_render_prepared_export.device_code" \
  --ptx "$build_dir/pm_u5_render_prepared_hdr.device_code" \
  --ptx "$build_dir/pm_u5_render_pixcake_export.device_code" \
  --output "$build_dir/cuda-native"
[[ -f "$build_dir/libpm_cuda_native.a" ]] || { echo 'missing native bridge archive' >&2; exit 4; }
native_members=(cuda_native.cpp.o cuda_native_images.o)
diff -u <(printf '%s\n' "${native_members[@]}" | sort) \
  <(ar t "$build_dir/libpm_cuda_native.a" | sort)
ar p "$build_dir/libpm_cuda_native.a" cuda_native.cpp.o >"$build_dir/cuda_native.cpp.o"
# Keep all object size gates, including the new source bridge and merged image object.
for artifact in "$build_dir/cuda_native.cpp.o" "$build_dir/cuda-native/cuda_native_images.o"; do
  (( $(wc -c <"$artifact") <= max_object )) || { echo 'native object exceeds existing budget' >&2; exit 4; }
done
ar qD "$bundle" "$build_dir/cuda_native.cpp.o" "$build_dir/cuda-native/cuda_native_images.o"
ranlib -D "$bundle"
expected_bundle_members+=("${native_members[@]}")
diff -u <(printf '%s\n' "${expected_bundle_members[@]}" | sort) <(ar t "$bundle" | sort)
archive_members="$(ar t "$bundle" | paste -sd, -)"
archive_member_count="${#expected_bundle_members[@]}"
linked_archive_sha256="$(sha256sum "$bundle" | awk '{print $1}')"
# Final authority is issued from the measured new archive, independently of its immutable base.
verify_hash "$bundle" "$(manifest_value linked_archive_sha256)"
cuda_native_bridge_object_sha256="$(sha256sum "$build_dir/cuda_native.cpp.o" | awk '{print $1}')"
cuda_native_object_sha256="$(sha256sum "$build_dir/cuda-native/cuda_native_images.o" | awk '{print $1}')"
cuda_native_report_sha256="$(sha256sum "$build_dir/cuda-native/cuda-native-build.json" | awk '{print $1}')"
verify_hash "$build_dir/cuda_native.cpp.o" "$(manifest_value cuda_native_bridge_object_sha256)"
verify_hash "$build_dir/cuda-native/cuda_native_images.o" "$(manifest_value cuda_native_object_sha256)"
verify_hash "$build_dir/cuda-native/cuda-native-build.json" "$(manifest_value cuda_native_report_sha256)"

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
u5_max_shared_memory_bytes=0
shared_sampled_schedules="$(grep -c 'store_in(MemoryType::GPUShared)' \
  "$source_dir/generator/tone_color.cpp")"
[[ "$shared_sampled_schedules" == "1" ]] || {
  echo "expected exactly one U6 block-shared sampled source schedule" >&2
  exit 4
}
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
  u5_ptx_buffers="$(max_ptx_device_buffers "$u5_device_code")"
  # Immutable color atlases are device constants, not caller ABI inputs.
  # Match each actual embedded planar buffer to its original asset.
  u5_embedded_lut_buffers="$(python3 - "$build_dir/pm_u5_render_${mode}.halide_generated.cpp" \
      "$source_dir/assets/pixcake/skin-whiten.rgb" "$source_dir/assets/pixcake/skin-ruddy.rgb" \
      "$source_dir/assets/pixcake/eye-pupil-sat.rgb" \
      "$source_dir/assets/pixcake/skin-cold.rgb" "$source_dir/assets/pixcake/skin-warm.rgb" \
      "$source_dir/assets/pixcake/skin-tint-green.rgb" "$source_dir/assets/pixcake/skin-tint-magenta.rgb" \
      "$source_dir/assets/pixcake/teeth-whiten.rgb" "$source_dir/assets/pixcake/teeth-bright.rgb" \
      "$source_dir/assets/pixcake/eye-white-area.lut" "$source_dir/assets/pixcake/eye-pupil-other.lut" \
      "$source_dir/assets/pixcake/eye-pupil-highlight.lut" \
      "$source_dir/generator/graph/moisturizing.h" "$source_dir/generator/graph/face_highlight_input_lut.h" \
      "$source_dir/generator/graph/pixcake_lut_data.h" \
      "$source_dir/assets/pixcake/skin-lightness.rgb" \
      "$source_dir/assets/pixcake/eyebrow-lut.rgb" "$source_dir/assets/pixcake/eyeshadow-lut.rgb" \
      "$source_dir/assets/pixcake/eye-sat-neg.rgb" "$source_dir/assets/pixcake/eye-sat-pos.rgb" \
      "$source_dir/assets/pixcake/eye-luma-neg.rgb" "$source_dir/assets/pixcake/eye-luma-pos.rgb" \
      "$source_dir/assets/pixcake/lip-sat-neg.rgb" "$source_dir/assets/pixcake/lip-sat-pos.rgb" \
      "$source_dir/assets/pixcake/lip-luma-neg.rgb" "$source_dir/assets/pixcake/lip-luma-pos.rgb" \
      "$source_dir/generator/graph/skin_translucency_curves.h" \
      "$source_dir/assets/portrait/portrait-contour-maps.bin" \
      "$source_dir/assets/portrait/skin-tone-preset-1.rgb" "$source_dir/assets/portrait/skin-tone-preset-2.rgb" \
      "$source_dir/assets/portrait/skin-tone-preset-3.rgb" "$source_dir/assets/portrait/skin-tone-preset-4.rgb" \
      "$source_dir/assets/portrait/skin-tone-preset-5.rgb" "$source_dir/assets/portrait/skin-tone-preset-6.rgb" \
      "$source_dir/assets/portrait/skin-tone-preset-7.rgb" "$source_dir/assets/portrait/skin-tone-preset-8.rgb" <<'PY'
from pathlib import Path
import math
import re
import struct
import sys
stub = Path(sys.argv[1]).read_text()
def planar(path):
    raw = path.read_bytes()
    assert len(raw) == 512 * 512 * 3, 'color atlas size changed'
    return b''.join(raw[channel::3] for channel in range(3))
def planar_contour(path):
    raw = path.read_bytes()
    assert len(raw) == 128 * 128 * 8, 'portrait contour atlas size changed'
    return b''.join(raw[channel::8] for channel in range(8))
def header_u8_matrix(path, sym, rows, cols):
    txt = path.read_text()
    m = re.search(rf'\b{sym}\b[^=]*=\s*\{{(.*?)\}};', txt, re.S)
    assert m, f'missing {sym} in {path}'
    body = re.sub(r'//[^\n]*', '', m.group(1))
    vals = bytes(int(v, 0) for v in re.findall(r'\b\d+\b', body))
    assert len(vals) == rows * cols, f'unexpected matrix len for {sym}: {len(vals)}'
    return vals
def packed_skin_presets_33(preset_paths):
    kGrid = 33
    out = bytearray(kGrid * kGrid * kGrid * 24)
    for preset, p in enumerate(preset_paths):
        raw = p.read_bytes()
        assert len(raw) == 512 * 512 * 3, f'preset LUT size changed: {p}'
        def s64(r, g, b, c):
            tx = (b % 8) * 64 + r
            ty = (b // 8) * 64 + g
            return float(raw[(ty * 512 + tx) * 3 + c])
        for bi in range(kGrid):
            bf = bi * (63.0 / 32.0)
            b0 = max(0, min(63, int(math.floor(bf))))
            b1 = min(b0 + 1, 63)
            fb = bf - b0
            for gi in range(kGrid):
                gf = gi * (63.0 / 32.0)
                g0 = max(0, min(63, int(math.floor(gf))))
                g1 = min(g0 + 1, 63)
                fg = gf - g0
                row = bi * kGrid + gi
                for ri in range(kGrid):
                    rf = ri * (63.0 / 32.0)
                    r0 = max(0, min(63, int(math.floor(rf))))
                    r1 = min(r0 + 1, 63)
                    fr = rf - r0
                    for c in range(3):
                        c00 = s64(r0, g0, b0, c) + (s64(r1, g0, b0, c) - s64(r0, g0, b0, c)) * fr
                        c10 = s64(r0, g1, b0, c) + (s64(r1, g1, b0, c) - s64(r0, g1, b0, c)) * fr
                        c01 = s64(r0, g0, b1, c) + (s64(r1, g0, b1, c) - s64(r0, g0, b1, c)) * fr
                        c11 = s64(r0, g1, b1, c) + (s64(r1, g1, b1, c) - s64(r0, g1, b1, c)) * fr
                        v = (c00 + (c10 - c00) * fg) + ((c01 + (c11 - c01) * fg) - (c00 + (c10 - c00) * fg)) * fb
                        idx = (preset * 3 + c) * (kGrid * kGrid * kGrid) + row * kGrid + ri
                        out[idx] = max(0, min(255, int(math.floor(v + 0.5))))
    return bytes(out)
def curve256(path):
    raw = path.read_bytes()
    assert len(raw) == 256, f'curve LUT size changed: {path}'
    return raw
def header_u8_256(path, sym):
    txt = path.read_text()
    m = re.search(rf'\b{sym}\b[^{{]*\{{+(.*?)\}}+;', txt, re.S)
    assert m, f'missing {sym} in {path}'
    vals = bytes(int(v, 0) for v in re.findall(r'\b\d+\b', m.group(1)))
    assert len(vals) == 256, f'unexpected length for {sym}: {len(vals)}'
    return vals
def header_f32_257_pair(path):
    txt = path.read_text()
    blocks = re.findall(r'static const float kData\[257\]\s*=\s*\{(.*?)\};', txt, re.S)
    assert len(blocks) == 2, f'expected 2 float[257] LUTs in {path}, got {len(blocks)}'
    out = []
    for blk in blocks:
        nums = [float(v.rstrip('fF')) for v in re.findall(r'[-+]?\d+\.\d+(?:[eE][-+]?\d+)?[fF]?', blk)]
        assert len(nums) == 257, f'unexpected float LUT len: {len(nums)}'
        out.append(struct.pack('<257f', *nums))
    return out
paths = list(map(Path, sys.argv[2:]))
assert len(paths) == 36, f'original color atlas source set changed: {len(paths)}'
pixcake_inv_lut, pixcake_fwd_lut = header_f32_257_pair(paths[14])
expected = [
    (planar(paths[0]), [('0', '512', '1'), ('0', '512', '512'), ('0', '3', '262144')]),
    (planar(paths[1]), [('0', '512', '1'), ('0', '512', '512'), ('0', '3', '262144')]),
    (planar(paths[2]), [('0', '512', '1'), ('0', '512', '512'), ('0', '3', '262144')]),
    (planar(paths[3]) + planar(paths[4]), [('0', '512', '1'), ('0', '512', '512'), ('0', '6', '262144')]),
    (planar(paths[5]) + planar(paths[6]), [('0', '512', '1'), ('0', '512', '512'), ('0', '6', '262144')]),
    (planar(paths[7]) + planar(paths[8]), [('0', '512', '1'), ('0', '512', '512'), ('0', '6', '262144')]),
    (curve256(paths[9]) + curve256(paths[10]) + curve256(paths[11]) +
     header_u8_256(paths[12], 'kMixCurve') + header_u8_256(paths[13], 'table_nearest_even'),
     [('0', '256', '1'), ('0', '5', '256')]),
    (pixcake_inv_lut, [('0', '257', '1')]),
    (pixcake_fwd_lut, [('0', '257', '1')]),
    (planar(paths[15]), [('0', '512', '1'), ('0', '512', '512'), ('0', '3', '262144')]),
    (planar(paths[16]), [('0', '512', '1'), ('0', '512', '512'), ('0', '3', '262144')]),
    (planar(paths[17]), [('0', '512', '1'), ('0', '512', '512'), ('0', '3', '262144')]),
    (planar(paths[18]) + planar(paths[19]), [('0', '512', '1'), ('0', '512', '512'), ('0', '6', '262144')]),
    (planar(paths[20]) + planar(paths[21]), [('0', '512', '1'), ('0', '512', '512'), ('0', '6', '262144')]),
    (planar(paths[22]) + planar(paths[23]), [('0', '512', '1'), ('0', '512', '512'), ('0', '6', '262144')]),
    (planar(paths[23]), [('0', '512', '1'), ('0', '512', '512'), ('0', '3', '262144')]),
    (planar(paths[24]) + planar(paths[25]), [('0', '512', '1'), ('0', '512', '512'), ('0', '6', '262144')]),
    (header_u8_matrix(paths[26], 'kCurveRows', 19, 256), [('0', '256', '1'), ('0', '19', '256')]),
    (planar_contour(paths[27]), [('0', '128', '1'), ('0', '128', '128'), ('0', '8', '16384')]),
    (packed_skin_presets_33(paths[28:36]), [('0', '33', '1'), ('0', '1089', '33'), ('0', '24', '35937')]),
]
arrays = list(re.finditer(r'static const HALIDE_ATTRIBUTE_ALIGN\(32\) uint8_t (_\w+)_data\[\] = \{(.*?)\};', stub, re.S))
assert len(arrays) == len(expected), f'unexpected embedded color atlas count: {len(arrays)} vs {len(expected)}'
for array in arrays:
    name, values = array.groups()
    actual = bytes(int(value) for value in re.findall(r'\d+', values))
    match = next((item for item in expected if item[0] == actual), None)
    assert match is not None, f'embedded color atlas differs from original RGB/curve assets ({name}, {len(actual)} bytes)'
    expected.remove(match)
    shape = re.search(re.escape(name) + r'_buffer_shape\[\] = \{(.*?)\};', stub, re.S)
    assert shape and re.findall(r'halide_dimension_t\((\d+), (\d+), (\d+)\)', shape[1]) == match[1], 'embedded color atlas layout changed'
assert not expected, 'original color atlas missing from generated module'
print(len(arrays))
PY
  )"
  (( u5_ptx_buffers <= u5_header_buffers + u5_embedded_lut_buffers )) || {
    echo "U5 $mode device arguments exceed host inputs plus verified embedded color LUTs" >&2
    exit 4
  }
  (( u5_header_buffers <= max_device_buffers && u5_ptx_buffers <= max_device_buffers )) || {
    echo "U5 $mode device buffers exceed resource budget" >&2
    exit 4
  }
  u5_ptx_size="$(wc -c <"$u5_device_code")"
  (( u5_ptx_size <= max_ptx )) || {
    echo "U5 $mode PTX exceeds resource budget" >&2
    exit 4
  }
  schedule_header="$source_dir/schedule/$mode.h"
  tile_width="$(awk '$1 == "constexpr" && $2 == "int" && $3 ~ /TileWidth$/ {gsub(/;/, "", $5); print $5; exit}' "$schedule_header")"
  tile_height="$(awk '$1 == "constexpr" && $2 == "int" && $3 ~ /TileHeight$/ {gsub(/;/, "", $5); print $5; exit}' "$schedule_header")"
  [[ "$tile_width" =~ ^[0-9]+$ && "$tile_height" =~ ^[0-9]+$ ]] || {
    echo "failed to parse U5 $mode tile dimensions" >&2
    exit 4
  }
  local_adjustment_shared_bytes="$(budget_value "local_adjustment_${mode}_shared_bytes")"
  expected_shared_memory_bytes=$((
    (tile_width + 2 * detail_shared_radius) *
    (tile_height + 2 * detail_shared_radius) *
    4 * 4 +
    local_adjustment_shared_bytes
  ))
  actual_shared_memory_bytes="$(
    probe_generated_shared_memory "$mode" "$tile_width" "$tile_height"
  )"
  if ! validate_shared_memory_usage "$actual_shared_memory_bytes" \
    "$expected_shared_memory_bytes" "$max_shared_memory"; then
    echo "generated U5 $mode shared memory is not the expected budgeted extent: actual=$actual_shared_memory_bytes expected=$expected_shared_memory_bytes maximum=$max_shared_memory" >&2
    exit 4
  fi
  if validate_shared_memory_usage "$((actual_shared_memory_bytes + 4))" \
    "$expected_shared_memory_bytes" "$max_shared_memory"; then
    echo "U5 $mode shared-memory validator accepted a widened generated footprint" >&2
    exit 4
  fi
  if validate_shared_memory_usage "$((max_shared_memory + 4))" \
    "$expected_shared_memory_bytes" "$max_shared_memory"; then
    echo "U5 $mode shared-memory validator accepted an over-budget footprint" >&2
    exit 4
  fi
  printf -v "u5_${mode}_shared_memory_bytes" '%s' \
    "$actual_shared_memory_bytes"
  if ! grep -aq '\.shared' "$u5_device_code"; then
    echo "U5 $mode is missing the budgeted block-shared sampled tile" >&2
    exit 4
  fi
  (( actual_shared_memory_bytes > u5_max_shared_memory_bytes )) && \
    u5_max_shared_memory_bytes="$actual_shared_memory_bytes"
  local_depot_bytes="$(
    grep -ao '__local_depot[0-9]*\[[0-9]*\]' "$u5_device_code" |
      sed -n 's/.*\[\([0-9][0-9]*\)\]/\1/p' | head -n1
  )"
  local_depot_bytes="${local_depot_bytes:-0}"
  if [[ ! "$local_depot_bytes" =~ ^[0-9]+$ ]] ||
     (( local_depot_bytes != expected_local_depot_bytes ||
        local_depot_bytes > max_local_depot_bytes )); then
    echo "U5 $mode CUDA local depot differs from its bounded contract: actual=$local_depot_bytes expected=$expected_local_depot_bytes maximum=$max_local_depot_bytes" >&2
    exit 4
  fi
  printf -v "u5_${mode}_local_depot_bytes" '%s' "$local_depot_bytes"
  u5_barriers="$(grep -a -c 'bar\.sync[[:space:]]\+0' "$u5_device_code")"
  [[ "$u5_barriers" == "4" ]] || {
    echo "expected one U5 $mode shared-tile barrier per RGBA channel, found $u5_barriers" >&2
    exit 4
  }
  (( u5_ptx_size > u5_max_ptx_bytes )) && u5_max_ptx_bytes="$u5_ptx_size"
  (( u5_ptx_buffers > u5_max_device_buffer_arguments )) && \
    u5_max_device_buffer_arguments="$u5_ptx_buffers"
done
pixcake_launch_call_sites=0
for mode in pixcake_preview pixcake_export pixcake_hdr; do
  u5_object="$build_dir/pm_u5_render_${mode}.o"
  u5_header="$build_dir/pm_u5_render_${mode}.h"
  u5_device_code="$build_dir/pm_u5_render_${mode}.device_code"
  u5_launch_calls="$(objdump -dr "$u5_object" | grep -c 'halide_cuda_run')"
  (( u5_launch_calls >= 1 )) || {
    echo "missing U5 $mode launch call sites" >&2
    exit 4
  }
  pixcake_launch_call_sites=$((pixcake_launch_call_sites + u5_launch_calls))
  u5_entries="$(grep -a -c '\.entry' "$u5_device_code")"
  [[ "$u5_entries" == "$u5_launch_calls" ]] || {
    echo "U5 $mode entry/launch mismatch: entries=$u5_entries launches=$u5_launch_calls" >&2
    exit 4
  }
  u5_header_buffers="$(grep -o 'struct halide_buffer_t \*' "$u5_header" | wc -l)"
  u5_ptx_buffers="$(max_ptx_device_buffers "$u5_device_code")"
  # Root/global pyramid stages add intermediate device buffers to individual
  # kernels; the host ABI count is not an upper bound for those kernels.
  (( u5_header_buffers <= max_device_buffers &&
     u5_ptx_buffers <= max_device_buffers )) || {
    echo "U5 $mode per-kernel device buffers exceed resource budget" >&2
    exit 4
  }
  u5_ptx_size="$(wc -c <"$u5_device_code")"
  (( u5_ptx_size <= max_ptx )) || {
    echo "U5 $mode PTX exceeds resource budget" >&2
    exit 4
  }
  local_depot_bytes="$(
    grep -ao '__local_depot[0-9]*\[[0-9]*\]' "$u5_device_code" |
      sed -n 's/.*\[\([0-9][0-9]*\)\]/\1/p' | head -n1
  )"
  local_depot_bytes="${local_depot_bytes:-0}"
  [[ "$local_depot_bytes" =~ ^[0-9]+$ ]] || {
    echo "invalid U5 $mode local depot report" >&2
    exit 4
  }
  (( local_depot_bytes <= max_local_depot_bytes )) || {
    echo "U5 $mode local depot exceeds resource budget" >&2
    exit 4
  }
  if [[ "$mode" != pixcake_hdr ]]; then
    schedule_mode="${mode#pixcake_}"
    schedule_header="$source_dir/schedule/$schedule_mode.h"
    tile_width="$(awk '$1 == "constexpr" && $2 == "int" && $3 ~ /TileWidth$/ {gsub(/;/, "", $5); print $5; exit}' "$schedule_header")"
    tile_height="$(awk '$1 == "constexpr" && $2 == "int" && $3 ~ /TileHeight$/ {gsub(/;/, "", $5); print $5; exit}' "$schedule_header")"
    expected_shared_memory_bytes="$(
      budget_value "portraiture_${schedule_mode}_shared_bytes"
    )"
    actual_shared_memory_bytes="$(
      probe_generated_shared_memory "$mode" "$tile_width" "$tile_height"
    )"
    if ! validate_shared_memory_usage "$actual_shared_memory_bytes" \
      "$expected_shared_memory_bytes" "$max_shared_memory"; then
      echo "generated U5 $mode shared memory exceeds its contract: actual=$actual_shared_memory_bytes expected=$expected_shared_memory_bytes maximum=$max_shared_memory" >&2
      exit 4
    fi
    (( actual_shared_memory_bytes > u5_max_shared_memory_bytes )) && \
      u5_max_shared_memory_bytes="$actual_shared_memory_bytes"
  fi
  (( u5_ptx_size > u5_max_ptx_bytes )) && u5_max_ptx_bytes="$u5_ptx_size"
  (( u5_ptx_buffers > u5_max_device_buffer_arguments )) && \
    u5_max_device_buffer_arguments="$u5_ptx_buffers"
done
for mode in prepare_portraiture prepared_export prepared_hdr; do
  function="pm_u5_render_${mode}"
  [[ "$mode" == prepare_portraiture ]] && function=pm_u5_prepare_portraiture
  generated_object="$build_dir/$function.o"
  generated_header="$build_dir/$function.h"
  generated_device="$build_dir/$function.device_code"
  launches="$(objdump -dr "$generated_object" | grep -c 'halide_cuda_run')"
  entries="$(grep -a -c '\.entry' "$generated_device")"
  header_buffers="$(grep -o 'struct halide_buffer_t \*' "$generated_header" | wc -l)"
  device_buffers="$(max_ptx_device_buffers "$generated_device")"
  ptx_size="$(wc -c <"$generated_device")"
  object_size="$(wc -c <"$generated_object")"
  depot="$(grep -ao '__local_depot[0-9]*\[[0-9]*\]' "$generated_device" |
    sed -n 's/.*\[\([0-9][0-9]*\)\]/\1/p' | sort -nr | head -n1 || true)"
  depot="${depot:-0}"
  (( launches > 0 && entries == launches && header_buffers <= max_device_buffers &&
     device_buffers <= max_device_buffers && ptx_size <= max_ptx &&
     object_size <= max_object && depot <= max_local_depot_bytes )) || {
    echo "U5 $mode exceeds the existing AOT resource contract" >&2
    exit 4
  }
  tile_height=8
  [[ "$mode" == prepare_portraiture ]] && tile_height=16
  shared="$(probe_generated_shared_memory "$mode" 16 "$tile_height")"
  validate_shared_memory_usage "$shared" 0 "$max_shared_memory" || {
    echo "U5 $mode shared memory differs from its zero-shared contract" >&2
    exit 4
  }
  (( ptx_size > u5_max_ptx_bytes )) && u5_max_ptx_bytes="$ptx_size"
  (( device_buffers > u5_max_device_buffer_arguments )) && u5_max_device_buffer_arguments="$device_buffers"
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
  "constexpr int kMaximumHalo = $warp_halo_pixels;" \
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
u5_hdr_device_code_sha256=$(sha256sum "$build_dir/pm_u5_render_hdr.device_code" | awk '{print $1}')
u5_pixcake_preview_device_code_sha256=$(sha256sum "$build_dir/pm_u5_render_pixcake_preview.device_code" | awk '{print $1}')
u5_pixcake_export_device_code_sha256=$(sha256sum "$build_dir/pm_u5_render_pixcake_export.device_code" | awk '{print $1}')
u5_pixcake_hdr_device_code_sha256=$(sha256sum "$build_dir/pm_u5_render_pixcake_hdr.device_code" | awk '{print $1}')
prepare_portraiture_device_code_sha256=$(sha256sum "$build_dir/pm_u5_prepare_portraiture.device_code" | awk '{print $1}')
prepared_export_device_code_sha256=$(sha256sum "$build_dir/pm_u5_render_prepared_export.device_code" | awk '{print $1}')
prepared_hdr_device_code_sha256=$(sha256sum "$build_dir/pm_u5_render_prepared_hdr.device_code" | awk '{print $1}')

for identity in "${aot_object_identities[@]}"; do
  artifact="${identity%%:*}"
  key="${identity#*:}"
  expected_identity="$(manifest_value "$key")"
  if [[ "$expected_identity" != "pending-u3-build" &&
        "$expected_identity" != "pending-u4-build" &&
        "$expected_identity" != "pending-u6-build" ]]; then
    verify_hash "$build_dir/$artifact" "$expected_identity"
  fi
done

cp "$halide_root/share/doc/Halide/LICENSE.txt" "$out_dir/Halide-LICENSE.txt"
cat >"$out_dir/aot-build-manifest.txt" <<EOF
schema_version=7
backend=cuda
cuda_native_enabled=true
cuda_native_architectures=$(manifest_value architectures)
cuda_native_maxntid=$(manifest_value maxntid)
cuda_native_ptxas_sha256=$(manifest_value ptxas_sha256)
cuda_native_fatbinary_sha256=$(manifest_value fatbinary_sha256)
cuda_native_bridge_sha256=$(manifest_value cuda_native_bridge_sha256)
cuda_native_header_sha256=$(manifest_value cuda_native_header_sha256)
cuda_native_contract_sha256=$(manifest_value cuda_native_contract_sha256)
cuda_native_builder_sha256=$(manifest_value cuda_native_builder_sha256)
cuda_native_bridge_object_sha256=$cuda_native_bridge_object_sha256
cuda_native_object_sha256=$cuda_native_object_sha256
cuda_native_report_sha256=$cuda_native_report_sha256
original_linked_archive_sha256=$original_linked_archive_sha256
archive_members=$archive_members
archive_member_count=$archive_member_count
cuda_native_runtime_dependency=libz.so.1
halide_version=$(manifest_value halide_version)
source_commit=$(manifest_value source_commit)
archive_sha256=$(manifest_value archive_sha256)
target_request=$(manifest_value target_request)
ptx_target=$(manifest_value ptx_target)
schedule_revision=$(manifest_value schedule_revision)
generator_sha256=$(manifest_value generator_sha256)
source_cache_sha256=$(manifest_value source_cache_sha256)
ai_host_sha256=$(manifest_value ai_host_sha256)
warp_cache_sha256=$(manifest_value warp_cache_sha256)
render_sha256=$(manifest_value render_sha256)
tone_color_sha256=$(manifest_value tone_color_sha256)
graph_common_sha256=$(manifest_value graph_common_sha256)
graph_detail_sha256=$(manifest_value graph_detail_sha256)
graph_portrait_sha256=$(manifest_value graph_portrait_sha256)
graph_portraiture_cpu_sha256=$(manifest_value graph_portraiture_cpu_sha256)
portraiture_cpu_contract_sha256=$(manifest_value portraiture_cpu_contract_sha256)
graph_bright_eye_sha256=$(manifest_value graph_bright_eye_sha256)
bright_eye_contract_sha256=$(manifest_value bright_eye_contract_sha256)
source_half_contract_sha256=$(manifest_value source_half_contract_sha256)
prepared_portraiture_contract_sha256=$(manifest_value prepared_portraiture_contract_sha256)
graph_moisturizing_sha256=$(manifest_value graph_moisturizing_sha256)
graph_hlfreq_sha256=$(manifest_value graph_hlfreq_sha256)
moisturizing_contract_sha256=$(manifest_value moisturizing_contract_sha256)
hlfreq_contract_sha256=$(manifest_value hlfreq_contract_sha256)
graph_skin_whiten_sha256=$(manifest_value graph_skin_whiten_sha256)
skin_whiten_contract_sha256=$(manifest_value skin_whiten_contract_sha256)
skin_whiten_lut_sha256=$(manifest_value skin_whiten_lut_sha256)
skin_ruddy_lut_sha256=$(manifest_value skin_ruddy_lut_sha256)
skin_cold_lut_sha256=$(manifest_value skin_cold_lut_sha256)
skin_warm_lut_sha256=$(manifest_value skin_warm_lut_sha256)
skin_tint_green_lut_sha256=$(manifest_value skin_tint_green_lut_sha256)
skin_tint_magenta_lut_sha256=$(manifest_value skin_tint_magenta_lut_sha256)
skin_temperature_contract_sha256=$(manifest_value skin_temperature_contract_sha256)
skin_color_contract_sha256=$(manifest_value skin_color_contract_sha256)
graph_teeth_whiten_sha256=$(manifest_value graph_teeth_whiten_sha256)
teeth_whiten_contract_sha256=$(manifest_value teeth_whiten_contract_sha256)
teeth_whiten_lut_sha256=$(manifest_value teeth_whiten_lut_sha256)
teeth_bright_lut_sha256=$(manifest_value teeth_bright_lut_sha256)
graph_composition_sha256=$(manifest_value graph_composition_sha256)
remove_cache_sha256=$(manifest_value remove_cache_sha256)
graph_remove_sha256=$(manifest_value graph_remove_sha256)
custom_mask_generator_sha256=$(manifest_value custom_mask_generator_sha256)
custom_mask_graph_sha256=$(manifest_value custom_mask_graph_sha256)
custom_mask_bridge_sha256=$(manifest_value custom_mask_bridge_sha256)
custom_mask_contract_sha256=$(manifest_value custom_mask_contract_sha256)
denoise_generator_sha256=$(manifest_value denoise_generator_sha256)
denoise_bridge_sha256=$(manifest_value denoise_bridge_sha256)
upstream_sources_sha256=$(manifest_value upstream_sources_sha256)
upstream_verifier_sha256=$(manifest_value upstream_verifier_sha256)
preview_schedule_sha256=$(manifest_value preview_schedule_sha256)
export_schedule_sha256=$(manifest_value export_schedule_sha256)
bridge_sha256=$(manifest_value bridge_sha256)
source_bridge_sha256=$(manifest_value source_bridge_sha256)
ai_bridge_sha256=$(manifest_value ai_bridge_sha256)
generator_contract_sha256=$(manifest_value generator_contract_sha256)
resource_budget_sha256=$(manifest_value resource_budget_sha256)
cmake_sha256=$(manifest_value cmake_sha256)
upstream_source_tree_verified=$provenance_source_tree_verified
graph_module_count=5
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
u5_pixcake_launch_call_sites=$pixcake_launch_call_sites
u5_max_ptx_bytes=$u5_max_ptx_bytes
u5_preview_shared_memory_bytes=$u5_preview_shared_memory_bytes
u5_export_shared_memory_bytes=$u5_export_shared_memory_bytes
u5_preview_local_depot_bytes=$u5_preview_local_depot_bytes
u5_export_local_depot_bytes=$u5_export_local_depot_bytes
u5_max_shared_memory_bytes=$u5_max_shared_memory_bytes
shared_memory_probe_verified=true
shared_memory_widening_negative_verified=true
u5_max_device_buffer_arguments=$u5_max_device_buffer_arguments
u5_preview_device_code_sha256=$u5_preview_device_code_sha256
u5_export_device_code_sha256=$u5_export_device_code_sha256
u5_hdr_device_code_sha256=$u5_hdr_device_code_sha256
u5_pixcake_preview_device_code_sha256=$u5_pixcake_preview_device_code_sha256
u5_pixcake_export_device_code_sha256=$u5_pixcake_export_device_code_sha256
u5_pixcake_hdr_device_code_sha256=$u5_pixcake_hdr_device_code_sha256
prepare_portraiture_device_code_sha256=$prepare_portraiture_device_code_sha256
prepared_export_device_code_sha256=$prepared_export_device_code_sha256
prepared_hdr_device_code_sha256=$prepared_hdr_device_code_sha256
linked_archive_sha256=$linked_archive_sha256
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
