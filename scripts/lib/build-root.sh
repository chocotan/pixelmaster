#!/usr/bin/env bash

# Initialize a private, repository-local build root for generated artifacts.
# Call after repo_root is defined.
pm_init_build_root() {
  local repository_root="${1:?repository root is required}"
  PM_PROJECT_ROOT="$(realpath -m "$repository_root")"
  PM_BUILD_ROOT="${PM_BUILD_ROOT:-$PM_PROJECT_ROOT/build}"
  [[ "$PM_BUILD_ROOT" == /* ]] || PM_BUILD_ROOT="$PM_PROJECT_ROOT/$PM_BUILD_ROOT"
  if [[ -L "$PM_BUILD_ROOT" ]]; then
    printf 'PM_BUILD_ROOT must not be a symlink: %s\n' "$PM_BUILD_ROOT" >&2
    return 1
  fi
  PM_BUILD_ROOT="$(realpath -m "$PM_BUILD_ROOT")"
  case "$PM_BUILD_ROOT" in
    "$PM_PROJECT_ROOT/build"|"$PM_PROJECT_ROOT/build"/*) ;;
    *)
      printf 'PM_BUILD_ROOT must resolve below the project build directory (%s/build): %s\n' \
        "$PM_PROJECT_ROOT" "$PM_BUILD_ROOT" >&2
      return 1
      ;;
  esac
  install -d -m 700 "$PM_BUILD_ROOT" "$PM_BUILD_ROOT/tmp" "$PM_BUILD_ROOT/evidence"
  PM_BUILD_TMP="$PM_BUILD_ROOT/tmp"
  export PM_PROJECT_ROOT PM_BUILD_ROOT PM_BUILD_TMP
}

pm_require_build_path() {
  local name="${1:?path name is required}"
  local value="${2:?path value is required}"
  local resolved
  resolved="$(realpath -m "$value")"
  case "$resolved" in
    "$PM_BUILD_ROOT"/*) ;;
    *)
      printf '%s must resolve below PM_BUILD_ROOT (%s): %s\n' \
        "$name" "$PM_BUILD_ROOT" "$value" >&2
      return 1
      ;;
  esac
  if [[ -L "$value" ]]; then
    printf '%s must not be a symlink: %s\n' "$name" "$value" >&2
    return 1
  fi
  printf '%s\n' "$resolved"
}

# Cargo build scripts use repository-local src-tauri/target OUT_DIRs. Allow only
# those and PM_BUILD_ROOT while preventing generated output from reaching source
# directories, /tmp, or another project.
pm_require_project_path() {
  local name="${1:?path name is required}"
  local value="${2:?path value is required}"
  local resolved
  resolved="$(realpath -m "$value")"
  case "$resolved" in
    "$PM_BUILD_ROOT"/*|"$PM_PROJECT_ROOT/src-tauri/target"/*) ;;
    *)
      printf '%s must resolve below PM_BUILD_ROOT or the repository Cargo target (%s/src-tauri/target): %s\n' \
        "$name" "$PM_PROJECT_ROOT" "$value" >&2
      return 1
      ;;
  esac
  if [[ -L "$value" ]]; then
    printf '%s must not be a symlink: %s\n' "$name" "$value" >&2
    return 1
  fi
  printf '%s\n' "$resolved"
}

pm_require_mutable_path() {
  local name="${1:?path name is required}"
  local resolved="${2:?resolved path is required}"
  case "$resolved" in
    "$PM_BUILD_ROOT"/qualified-*)
      printf '%s must not target immutable qualified assets: %s\n' "$name" "$resolved" >&2
      return 1
      ;;
  esac
  printf '%s\n' "$resolved"
}

pm_require_mutable_build_path() {
  local name="${1:?path name is required}"
  local resolved
  resolved="$(pm_require_build_path "$name" "${2:?path value is required}")" || return 1
  pm_require_mutable_path "$name" "$resolved"
}

pm_require_mutable_project_path() {
  local name="${1:?path name is required}"
  local resolved
  resolved="$(pm_require_project_path "$name" "${2:?path value is required}")" || return 1
  pm_require_mutable_path "$name" "$resolved"
}
