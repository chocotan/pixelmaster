#!/usr/bin/env bash

export PM_WORKER_VERSION=v24

pm_versioned_worker_dir() {
  printf '%s/backend-workers-%s\n' "${PM_BUILD_ROOT:?PM_BUILD_ROOT is required}" "$PM_WORKER_VERSION"
}
