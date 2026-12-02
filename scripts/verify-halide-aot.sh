#!/usr/bin/env bash
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/lib/build-root.sh"
pm_init_build_root "$repo_root"

if [[ -z "${PM_HALIDE_ARCHIVE:-}" && -z "${PM_HALIDE_ROOT:-}" ]]; then
  echo "verify-halide-aot requires PM_HALIDE_ARCHIVE or PM_HALIDE_ROOT" >&2
  exit 2
fi

if [[ -n "${PM_HALIDE_AOT_OUTPUT:-}" ]]; then
  work="$(pm_require_mutable_build_path PM_HALIDE_AOT_OUTPUT "$PM_HALIDE_AOT_OUTPUT")"
  rm -rf "$work"
  install -d -m 700 "$work"
else
  work="$(mktemp -d "$PM_BUILD_TMP/halide-aot-repro.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi

PM_HALIDE_GENERATOR_BUDGET_OUTPUT="$work/generator-budget" \
  scripts/verify-halide-generator-budget.sh

PM_HALIDE_GENERATOR_BUDGET_ATTESTED=1 \
  scripts/build-halide-pipeline.sh --out "$work/first"
PM_HALIDE_GENERATOR_BUDGET_ATTESTED=1 \
  scripts/build-halide-pipeline.sh --out "$work/second"

mapfile -t first_artifacts < <(
  find "$work/first/cmake" -maxdepth 1 -type f \( \
    -name 'pm_u*.o' -o \
    -name 'pm_u*.h' -o \
    -name 'pm_u*.device_code' -o \
    -name 'pm_u*.stmt' -o \
    -name 'pm_runtime.o' -o \
    -name 'libpm_*.a' \
  \) -printf '%f\n' | sort
)
mapfile -t second_artifacts < <(
  find "$work/second/cmake" -maxdepth 1 -type f \( \
    -name 'pm_u*.o' -o \
    -name 'pm_u*.h' -o \
    -name 'pm_u*.device_code' -o \
    -name 'pm_u*.stmt' -o \
    -name 'pm_runtime.o' -o \
    -name 'libpm_*.a' \
  \) -printf '%f\n' | sort
)
if [[ "${first_artifacts[*]}" != "${second_artifacts[*]}" || ${#first_artifacts[@]} -eq 0 ]]; then
  echo "Halide AOT reproducibility produced a different artifact set" >&2
  exit 3
fi

for artifact in "${first_artifacts[@]}"; do
  first_sha="$(sha256sum "$work/first/cmake/$artifact" | awk '{print $1}')"
  second_sha="$(sha256sum "$work/second/cmake/$artifact" | awk '{print $1}')"
  if [[ "$first_sha" != "$second_sha" ]]; then
    echo "Halide AOT reproducibility failure for $artifact" >&2
    exit 3
  fi
done

cmp "$work/first/aot-build-manifest.txt" "$work/second/aot-build-manifest.txt"
for build in first second; do
  [[ -s "$work/$build/aot-build-attestation.txt" ]] || {
    echo "Halide AOT build is missing volatile generator attestation" >&2
    exit 3
  }
  if grep -Eq '^canonical_generator_(runtime|memory_peak)=' \
    "$work/$build/aot-build-manifest.txt"; then
    echo "deterministic AOT manifest contains volatile cgroup measurements" >&2
    exit 3
  fi
done
cmp "$work/first/Halide-LICENSE.txt" "$work/second/Halide-LICENSE.txt"

entry_count="$(grep -a -c '\.entry' "$work/first/cmake/pm_u1_candidate.device_code")"
[[ "$entry_count" == "1" ]] || { echo "expected one CUDA kernel entry" >&2; exit 3; }
grep -aq '\.target sm_86' "$work/first/cmake/pm_u1_candidate.device_code"

for mode in preview export; do
  u5_device="$work/first/cmake/pm_u5_render_${mode}.device_code"
  [[ "$(grep -a -c '\.entry' "$u5_device")" == "1" ]] || {
    echo "expected one U5 $mode CUDA kernel entry" >&2
    exit 3
  }
  grep -aq '\.target sm_86' "$u5_device"
done

if nm -C -A "$work/first/cmake/libpm_halide_u1.a" | grep -E 'LLVMInitialize|llvm::|Halide::Internal::CodeGen|Halide::Internal::IRMutator' >/dev/null; then
  echo "U4 worker bundle unexpectedly contains Halide compiler or LLVM symbols" >&2
  exit 3
fi

printf 'Halide U5 AOT identity and reproducibility passed (%d artifacts): %s\n' \
  "${#first_artifacts[@]}" "$work/first/aot-build-manifest.txt"
