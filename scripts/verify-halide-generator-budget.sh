#!/usr/bin/env bash
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"
source_dir="$repo_root/src-tauri/pm-halide-worker/halide"
manifest="$source_dir/aot-manifest.toml"
budget="$source_dir/resource-budget.toml"
output_dir="${PM_HALIDE_GENERATOR_BUDGET_OUTPUT:-$PM_BUILD_ROOT/evidence/generator-budget}"
output_dir="$(pm_require_mutable_project_path PM_HALIDE_GENERATOR_BUDGET_OUTPUT "$output_dir")"

if [[ -n "${PM_HALIDE_ARCHIVE:-}" && -n "${PM_HALIDE_ROOT:-}" ]]; then
  echo "set exactly one of PM_HALIDE_ARCHIVE or PM_HALIDE_ROOT" >&2
  exit 2
fi
if [[ -z "${PM_HALIDE_ARCHIVE:-}" && -z "${PM_HALIDE_ROOT:-}" ]]; then
  echo "verify-halide-generator-budget requires PM_HALIDE_ARCHIVE or PM_HALIDE_ROOT" >&2
  exit 2
fi
if ! command -v systemd-run >/dev/null 2>&1 || ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "verify-halide-generator-budget requires an active systemd user manager" >&2
  exit 2
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "verify-halide-generator-budget requires python3 for upstream provenance" >&2
  exit 2
fi

budget_value() {
  local key="$1"
  awk -F' = ' -v key="$key" '$1 == key {print $2; exit}' "$budget"
}

manifest_value() {
  local key="$1"
  awk -F' = ' -v key="$key" '$1 == key {gsub(/^"|"$/, "", $2); print $2; exit}' "$manifest"
}

verify_hash() {
  local path="$1"
  local expected="$2"
  local actual
  [[ -f "$path" ]] || { echo "required pinned input is missing: $path" >&2; exit 3; }
  actual="$(sha256sum "$path" | awk '{print $1}')"
  [[ "$actual" == "$expected" ]] || {
    echo "pinned input hash mismatch for $path" >&2
    exit 3
  }
}

max_rss_bytes="$(budget_value max_generator_rss_bytes)"
max_seconds="$(budget_value max_generator_seconds)"
max_swap_bytes="$(budget_value max_generator_swap_bytes)"
max_parallelism="$(budget_value max_generator_parallelism)"
for value in "$max_rss_bytes" "$max_seconds" "$max_swap_bytes" "$max_parallelism"; do
  [[ "$value" =~ ^[0-9]+$ ]] || {
    echo "generator build budget contains a non-integer value: $value" >&2
    exit 3
  }
done
(( max_rss_bytes >= 268435456 )) || {
  echo "generator RSS budget is too small to be a meaningful Halide build envelope" >&2
  exit 3
}
(( max_seconds > 0 )) || { echo "generator time budget must be positive" >&2; exit 3; }
(( max_parallelism >= 1 && max_parallelism <= 8 )) || {
  echo "generator parallelism must stay between 1 and 8" >&2
  exit 3
}

rm -rf "$output_dir"
mkdir -m 700 -p "$output_dir"
if [[ -n "${PM_HALIDE_ARCHIVE:-}" ]]; then
  archive="$(realpath "$PM_HALIDE_ARCHIVE")"
  expected_archive="$(awk -F' = ' '$1 == "archive_sha256" {gsub(/^"|"$/, "", $2); print $2; exit}' \
    "$source_dir/aot-manifest.toml")"
  actual_archive="$(sha256sum "$archive" | awk '{print $1}')"
  [[ "$actual_archive" == "$expected_archive" ]] || {
    echo "Halide archive SHA-256 differs from the pinned manifest" >&2
    exit 3
  }
  mkdir -m 700 -p "$output_dir/toolchain"
  tar -xzf "$archive" -C "$output_dir/toolchain"
  mapfile -t roots < <(find "$output_dir/toolchain" -mindepth 1 -maxdepth 1 -type d -print)
  (( ${#roots[@]} == 1 )) || {
    echo "official Halide archive must contain exactly one top-level directory" >&2
    exit 3
  }
  halide_root="${roots[0]}"
else
  halide_root="$(realpath "$PM_HALIDE_ROOT")"
fi
verify_hash "$halide_root/lib/libHalide.a" "$(manifest_value lib_halide_a_sha256)"
verify_hash "$halide_root/lib/libHalide.so.21.0.0" "$(manifest_value lib_halide_so_sha256)"
verify_hash "$halide_root/include/Halide.h" "$(manifest_value halide_h_sha256)"
verify_hash "$halide_root/include/HalideRuntime.h" "$(manifest_value runtime_h_sha256)"
verify_hash "$halide_root/include/HalideBuffer.h" "$(manifest_value buffer_h_sha256)"
verify_hash "$halide_root/lib/cmake/Halide/HalideConfig.cmake" "$(manifest_value cmake_config_sha256)"
verify_hash "$halide_root/bin/gengen" "$(manifest_value gengen_sha256)"
verify_hash "$halide_root/bin/get_host_target" "$(manifest_value host_target_tool_sha256)"
verify_hash "$source_dir/generator/tone_color.cpp" "$(manifest_value tone_color_sha256)"
verify_hash "$source_dir/generator/graph/common.h" "$(manifest_value graph_common_sha256)"
verify_hash "$source_dir/generator/graph/detail.h" "$(manifest_value graph_detail_sha256)"
verify_hash "$source_dir/generator/graph/portrait.h" "$(manifest_value graph_portrait_sha256)"
verify_hash "$source_dir/generator/graph/portraiture_cpu.h" "$(manifest_value graph_portraiture_cpu_sha256)"
verify_hash "$source_dir/tests/portraiture_cpu_contract.cpp" "$(manifest_value portraiture_cpu_contract_sha256)"
verify_hash "$source_dir/generator/graph/moisturizing.h" "$(manifest_value graph_moisturizing_sha256)"
verify_hash "$source_dir/generator/graph/hlfreq.h" "$(manifest_value graph_hlfreq_sha256)"
verify_hash "$source_dir/tests/moisturizing_contract.cpp" "$(manifest_value moisturizing_contract_sha256)"
verify_hash "$source_dir/tests/hlfreq_contract.cpp" "$(manifest_value hlfreq_contract_sha256)"
verify_hash "$source_dir/generator/graph/skin_whiten.h" "$(manifest_value graph_skin_whiten_sha256)"
verify_hash "$source_dir/tests/skin_whiten_contract.cpp" "$(manifest_value skin_whiten_contract_sha256)"
verify_hash "$source_dir/assets/pixcake/skin-whiten.rgb" "$(manifest_value skin_whiten_lut_sha256)"
verify_hash "$source_dir/assets/pixcake/skin-ruddy.rgb" "$(manifest_value skin_ruddy_lut_sha256)"
verify_hash "$source_dir/tests/skin_color_contract.cpp" "$(manifest_value skin_color_contract_sha256)"
verify_hash "$source_dir/generator/graph/teeth_whiten.h" "$(manifest_value graph_teeth_whiten_sha256)"
verify_hash "$source_dir/tests/teeth_whiten_contract.cpp" "$(manifest_value teeth_whiten_contract_sha256)"
verify_hash "$source_dir/assets/pixcake/teeth-whiten.rgb" "$(manifest_value teeth_whiten_lut_sha256)"
verify_hash "$source_dir/assets/pixcake/teeth-bright.rgb" "$(manifest_value teeth_bright_lut_sha256)"
verify_hash "$source_dir/generator/graph/composition.h" "$(manifest_value graph_composition_sha256)"
verify_hash "$source_dir/tests/lightcraft_color_contract.cpp" "$(manifest_value lightcraft_color_contract_sha256)"
verify_hash "$source_dir/upstream-sources.toml" "$(manifest_value upstream_sources_sha256)"
verify_hash "$repo_root/scripts/verify-halide-upstream-sources.py" "$(manifest_value upstream_verifier_sha256)"
verify_hash "$source_dir/schedule/preview.h" "$(manifest_value preview_schedule_sha256)"
verify_hash "$source_dir/schedule/export.h" "$(manifest_value export_schedule_sha256)"
verify_hash "$source_dir/CMakeLists.txt" "$(manifest_value cmake_sha256)"
verify_hash "$budget" "$(manifest_value resource_budget_sha256)"

provenance_args=(
  --ledger "$source_dir/upstream-sources.toml"
  --manifest "$manifest"
  --project-root "$repo_root"
)
if [[ -n "${PM_HALIDE_SOURCE_ROOT:-}" ]]; then
  provenance_args+=(--source-root "$PM_HALIDE_SOURCE_ROOT")
fi
python3 "$repo_root/scripts/verify-halide-upstream-sources.py" "${provenance_args[@]}"

build_dir="$output_dir/cmake"
cmake -G Ninja -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release \
  -DHalide_DIR="$halide_root/lib/cmake/Halide" \
  -DPM_HALIDE_TARGET=host-cuda-cuda_capability_86

mapfile -t targets < <(
  ninja -C "$build_dir" -t targets all |
    awk -F: '$1 ~ /^pm_u[0-9]+_[A-Za-z0-9_]+$/ && $1 !~ /(_artifacts|_generator_contract)$/ && $2 ~ /phony/ {print $1}' |
    sort -u
)
(( ${#targets[@]} > 0 )) || {
  echo "CMake exposed no Halide AOT generator targets" >&2
  exit 3
}

# The CUDA export generator can legitimately approach the hard RSS budget.
# With no swap, setting MemoryHigh to 75% causes prolonged reclaim throttling
# instead of a bounded build.  Keep MemoryHigh at the hard ceiling so the
# cgroup enforces the budget without introducing an artificial stall.
memory_high_bytes="$max_rss_bytes"
report="$output_dir/generator-budget-report.txt"
{
  printf 'schema_version=2\n'
  printf 'target=host-cuda-cuda_capability_86\n'
  printf 'halide_lib_sha256=%s\n' "$(sha256sum "$halide_root/lib/libHalide.a" | awk '{print $1}')"
  printf 'tone_color_sha256=%s\n' "$(sha256sum "$source_dir/generator/tone_color.cpp" | awk '{print $1}')"
  printf 'graph_common_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/common.h" | awk '{print $1}')"
  printf 'graph_detail_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/detail.h" | awk '{print $1}')"
  printf 'graph_portrait_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/portrait.h" | awk '{print $1}')"
  printf 'graph_portraiture_cpu_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/portraiture_cpu.h" | awk '{print $1}')"
  printf 'portraiture_cpu_contract_sha256=%s\n' "$(sha256sum "$source_dir/tests/portraiture_cpu_contract.cpp" | awk '{print $1}')"
  printf 'graph_moisturizing_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/moisturizing.h" | awk '{print $1}')"
  printf 'graph_hlfreq_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/hlfreq.h" | awk '{print $1}')"
  printf 'moisturizing_contract_sha256=%s\n' "$(sha256sum "$source_dir/tests/moisturizing_contract.cpp" | awk '{print $1}')"
  printf 'hlfreq_contract_sha256=%s\n' "$(sha256sum "$source_dir/tests/hlfreq_contract.cpp" | awk '{print $1}')"
  printf 'graph_skin_whiten_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/skin_whiten.h" | awk '{print $1}')"
  printf 'skin_whiten_contract_sha256=%s\n' "$(sha256sum "$source_dir/tests/skin_whiten_contract.cpp" | awk '{print $1}')"
  printf 'skin_whiten_lut_sha256=%s\n' "$(sha256sum "$source_dir/assets/pixcake/skin-whiten.rgb" | awk '{print $1}')"
  printf 'skin_ruddy_lut_sha256=%s\n' "$(sha256sum "$source_dir/assets/pixcake/skin-ruddy.rgb" | awk '{print $1}')"
  printf 'skin_color_contract_sha256=%s\n' "$(sha256sum "$source_dir/tests/skin_color_contract.cpp" | awk '{print $1}')"
  printf 'graph_teeth_whiten_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/teeth_whiten.h" | awk '{print $1}')"
  printf 'teeth_whiten_contract_sha256=%s\n' "$(sha256sum "$source_dir/tests/teeth_whiten_contract.cpp" | awk '{print $1}')"
  printf 'teeth_whiten_lut_sha256=%s\n' "$(sha256sum "$source_dir/assets/pixcake/teeth-whiten.rgb" | awk '{print $1}')"
  printf 'teeth_bright_lut_sha256=%s\n' "$(sha256sum "$source_dir/assets/pixcake/teeth-bright.rgb" | awk '{print $1}')"
  printf 'graph_composition_sha256=%s\n' "$(sha256sum "$source_dir/generator/graph/composition.h" | awk '{print $1}')"
  printf 'upstream_sources_sha256=%s\n' "$(sha256sum "$source_dir/upstream-sources.toml" | awk '{print $1}')"
  printf 'cmake_sha256=%s\n' "$(sha256sum "$source_dir/CMakeLists.txt" | awk '{print $1}')"
  printf 'max_generator_rss_bytes=%s\n' "$max_rss_bytes"
  printf 'max_generator_seconds=%s\n' "$max_seconds"
  printf 'max_generator_swap_bytes=%s\n' "$max_swap_bytes"
  printf 'max_generator_parallelism=%s\n' "$max_parallelism"
  printf 'generator_count=%s\n' "${#targets[@]}"
} >"$report"

for target in "${targets[@]}"; do
  unit="pixelmaster-${target//_/-}-budget-$$"
  log="$output_dir/$target.log"
  printf 'qualifying %s under %s bytes / %ss / %s swap bytes\n' \
    "$target" "$max_rss_bytes" "$max_seconds" "$max_swap_bytes"
  systemd-run --user --wait --pipe --collect --unit="$unit" \
    -p MemoryAccounting=yes \
    -p MemoryHigh="$memory_high_bytes" \
    -p MemoryMax="$max_rss_bytes" \
    -p MemorySwapMax="$max_swap_bytes" \
    -p OOMPolicy=stop \
    -p RuntimeMaxSec="${max_seconds}s" \
    /usr/bin/cmake --build "$build_dir" --target "$target" -j1 \
    2>&1 | tee "$log"
  grep -Fq 'Finished with result: success' "$log" || {
    echo "systemd did not attest a successful bounded build for $target" >&2
    exit 4
  }
  [[ -f "$build_dir/$target.o" && -f "$build_dir/lib$target.a" ]] || {
    echo "bounded build did not produce the expected AOT artifacts for $target" >&2
    exit 4
  }
  runtime="$(sed -n 's/^[[:space:]]*Service runtime: //p' "$log" | head -1)"
  peak="$(sed -n 's/^[[:space:]]*Memory peak: //p' "$log" | head -1)"
  [[ -n "$runtime" && -n "$peak" ]] || {
    echo "bounded build report is missing runtime or memory evidence for $target" >&2
    exit 4
  }
  printf 'generator=%s runtime=%s memory_peak=%s object_sha256=%s\n' \
    "$target" "$runtime" "$peak" "$(sha256sum "$build_dir/$target.o" | awk '{print $1}')" \
    >>"$report"
done

chmod 600 "$report" "$output_dir"/*.log
printf 'Halide generator resource budget passed: %s\n' "$report"
