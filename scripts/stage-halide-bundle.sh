#!/usr/bin/env bash
# Stage one verified backend worker and its AOT identity for Tauri bundling.
set -euo pipefail
umask 077

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
backend="${1:?usage: stage-halide-bundle.sh BACKEND WORKER AOT_BUILD_DIR}"
worker="${2:?usage: stage-halide-bundle.sh BACKEND WORKER AOT_BUILD_DIR}"
aot_build_dir="${3:?usage: stage-halide-bundle.sh BACKEND WORKER AOT_BUILD_DIR}"
case "$backend" in cuda|opencl|cpu) ;; *) printf 'invalid backend: %s\n' "$backend" >&2; exit 2 ;; esac

[[ -f "$worker" && -x "$worker" && ! -L "$worker" ]] || {
  printf 'bundle worker must be an executable regular file\n' >&2
  exit 1
}
[[ -d "$aot_build_dir" && ! -L "$aot_build_dir" ]] || {
  printf 'AOT build directory must be a real directory\n' >&2
  exit 1
}
aot_build_dir="$(realpath -e "$aot_build_dir")"
manifest="$aot_build_dir/aot-build-manifest.txt"
archive="$aot_build_dir/cmake/libpm_halide_u1.a"
license="$aot_build_dir/Halide-LICENSE.txt"
for file in "$manifest" "$archive" "$license"; do
  [[ -f "$file" && ! -L "$file" ]] || {
    printf 'required bundle authority is missing: %s\n' "${file##*/}" >&2
    exit 1
  }
done

identity="$($worker aot-build-identity)"
manifest_sha="$(sha256sum "$manifest" | awk '{print $1}')"
archive_sha="$(sha256sum "$archive" | awk '{print $1}')"
jq -e --arg backend "$backend" --arg manifest "$manifest_sha" --arg archive "$archive_sha" '
  .schema_version == 3 and
  .backend == $backend and
  .deterministic_manifest_sha256 == $manifest and
  .artifacts.linked_archive_sha256 == $archive
' <<<"$identity" >/dev/null

grep -Fxq "backend=$backend" "$manifest" || {
  printf 'AOT manifest backend mismatch\n' >&2
  exit 1
}

target_triple="$(rustc -vV | awk '$1 == "host:" { value = $2 } END { print value }')"
[[ -n "$target_triple" && "$target_triple" != */* ]] || {
  printf 'failed to resolve the Rust host target triple\n' >&2
  exit 1
}

binary_dir="$repo_root/src-tauri/binaries"
resource_root="$repo_root/src-tauri/bundle/halide"
resource_dir="$resource_root/$backend"
install -d -m 700 "$binary_dir" "$resource_root" "$resource_dir"
staged_worker="$binary_dir/pm-halide-worker-$backend-$target_triple"
worker_tmp="$(mktemp "$binary_dir/.pm-halide-worker-$backend.XXXXXX")"
manifest_tmp="$(mktemp "$resource_dir/.aot-build-manifest.XXXXXX")"
license_tmp="$(mktemp "$resource_root/.Halide-LICENSE.XXXXXX")"
rollback_dir="$(mktemp -d "$repo_root/src-tauri/.halide-stage-rollback.XXXXXX")"
staged_manifest="$resource_dir/aot-build-manifest.txt"
staged_license="$resource_root/Halide-LICENSE.txt"
worker_existed=false
manifest_existed=false
license_existed=false
[[ -f "$staged_worker" ]] && { cp -p "$staged_worker" "$rollback_dir/worker"; worker_existed=true; }
[[ -f "$staged_manifest" ]] && { cp -p "$staged_manifest" "$rollback_dir/manifest"; manifest_existed=true; }
[[ -f "$staged_license" ]] && { cp -p "$staged_license" "$rollback_dir/license"; license_existed=true; }
committed=false
cleanup() {
  rm -f "$worker_tmp" "$manifest_tmp" "$license_tmp"
  if [[ "$committed" != true ]]; then
    if [[ "$worker_existed" == true ]]; then cp -p "$rollback_dir/worker" "$staged_worker"; else rm -f "$staged_worker"; fi
    if [[ "$manifest_existed" == true ]]; then cp -p "$rollback_dir/manifest" "$staged_manifest"; else rm -f "$staged_manifest"; fi
    if [[ "$license_existed" == true ]]; then cp -p "$rollback_dir/license" "$staged_license"; else rm -f "$staged_license"; fi
  fi
  rm -rf "$rollback_dir"
}
trap cleanup EXIT
install -m 755 "$worker" "$worker_tmp"
install -m 644 "$manifest" "$manifest_tmp"
install -m 644 "$license" "$license_tmp"
staged_identity="$($worker_tmp aot-build-identity)"
[[ "$staged_identity" == "$identity" ]] || {
  printf 'staged worker identity differs from the verified source worker\n' >&2
  exit 1
}
[[ "$(sha256sum "$worker_tmp" | awk '{print $1}')" == "$(sha256sum "$worker" | awk '{print $1}')" ]]
[[ "$(sha256sum "$manifest_tmp" | awk '{print $1}')" == "$manifest_sha" ]]
if [[ -f "$resource_root/Halide-LICENSE.txt" ]]; then
  cmp -s "$license_tmp" "$resource_root/Halide-LICENSE.txt" || {
    printf 'Halide license differs across backend authorities\n' >&2
    exit 1
  }
fi
mv -f "$worker_tmp" "$staged_worker"
mv -f "$manifest_tmp" "$staged_manifest"
mv -f "$license_tmp" "$staged_license"
committed=true
cleanup
trap - EXIT

printf 'backend=%s\n' "$backend"
printf 'target_triple=%s\n' "$target_triple"
printf 'worker_sha256=%s\n' "$(sha256sum "$staged_worker" | awk '{print $1}')"
printf 'aot_manifest_sha256=%s\n' "$manifest_sha"
printf 'linked_archive_sha256=%s\n' "$archive_sha"
