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

for artifact in \
  pm_u1_candidate.o \
  pm_runtime.o \
  pm_u1_candidate.device_code \
  pm_u1_candidate.h \
  pm_u3_source_build.o \
  pm_u3_source_mip.o \
  pm_u3_source_analysis.o \
  pm_u3_source_preview.o \
  pm_u3_source_preview_affine.o \
  pm_u3_ai_prepare.o \
  pm_u3_ai_prepare_affine.o \
  pm_u3_ai_finite_copy.o \
  pm_u3_lama_mask_prepare.o \
  pm_u3_ai_argmax.o \
  pm_u3_mask_resample.o \
  pm_u3_skin_chroma_reference.o \
  pm_u3_skin_morphology.o \
  pm_u3_stroke_raster.o \
  pm_u3_lama_compose.o \
  pm_u3_lama_restore_compose.o \
  pm_u3_semantic_mask.o \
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
  echo "U3 worker bundle unexpectedly contains Halide compiler or LLVM symbols" >&2
  exit 3
fi

printf 'Halide U3 AOT identity and reproducibility passed: %s\n' "$work/first/aot-build-manifest.txt"
