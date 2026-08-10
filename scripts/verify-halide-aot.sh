#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ -z "${PM_HALIDE_ARCHIVE:-}" && -z "${PM_HALIDE_ROOT:-}" ]]; then
  echo "verify-halide-aot requires PM_HALIDE_ARCHIVE or PM_HALIDE_ROOT" >&2
  exit 2
fi

work="$(mktemp -d -t pixelmaster-halide-aot.XXXXXX)"
trap 'rm -rf "$work"' EXIT

scripts/build-halide-pipeline.sh --out "$work/first"
scripts/build-halide-pipeline.sh --out "$work/second"

mapfile -t first_objects < <(
  find "$work/first/cmake" -maxdepth 1 -type f -name 'pm_u*.o' -printf '%f\n' | sort
)
mapfile -t second_objects < <(
  find "$work/second/cmake" -maxdepth 1 -type f -name 'pm_u*.o' -printf '%f\n' | sort
)
if [[ "${first_objects[*]}" != "${second_objects[*]}" || ${#first_objects[@]} -eq 0 ]]; then
  echo "Halide AOT reproducibility produced a different object set" >&2
  exit 3
fi

for artifact in \
  "${first_objects[@]}" \
  pm_runtime.o \
  pm_u1_candidate.device_code \
  pm_u1_candidate.h \
  libpm_candidate_bridge.a \
  libpm_source_bridge.a \
  libpm_ai_bridge.a \
  libpm_halide_u1.a; do
  first_sha="$(sha256sum "$work/first/cmake/$artifact" | awk '{print $1}')"
  second_sha="$(sha256sum "$work/second/cmake/$artifact" | awk '{print $1}')"
  if [[ "$first_sha" != "$second_sha" ]]; then
    echo "Halide AOT reproducibility failure for $artifact" >&2
    exit 3
  fi
done

cmp "$work/first/aot-build-manifest.txt" "$work/second/aot-build-manifest.txt"
cmp "$work/first/Halide-LICENSE.txt" "$work/second/Halide-LICENSE.txt"

entry_count="$(grep -a -c '\.entry' "$work/first/cmake/pm_u1_candidate.device_code")"
[[ "$entry_count" == "1" ]] || { echo "expected one CUDA kernel entry" >&2; exit 3; }
grep -aq '\.target sm_86' "$work/first/cmake/pm_u1_candidate.device_code"

if nm -C -A "$work/first/cmake/libpm_halide_u1.a" | grep -E 'LLVMInitialize|llvm::|Halide::Internal::CodeGen|Halide::Internal::IRMutator' >/dev/null; then
  echo "U4 worker bundle unexpectedly contains Halide compiler or LLVM symbols" >&2
  exit 3
fi

printf 'Halide U4 AOT identity and reproducibility passed: %s\n' "$work/first/aot-build-manifest.txt"
