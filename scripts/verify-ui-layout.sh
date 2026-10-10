#!/usr/bin/env bash
# Current native layout gate. The pre-Classic fixed coordinates are superseded.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "$repo/scripts/verify-classic-layout.py"
