#!/usr/bin/env bash
# Parallel FFHQ download via aria2c (HF mirror marcosv/ffhq-dataset, CC licence).
# Each connection is throttled ~0.35 MB/s by the CDN, so we fan out heavily: -j jobs × -x connections.
# Usage: tools/download_ffhq_aria.sh <parts...>   e.g. tools/download_ffhq_aria.sh 1 2 3
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/data/shared/ffhq/images"
JOBS=${JOBS:-8}; CONN=${CONN:-4}
mkdir -p "$OUT"
for P in "$@"; do
  D="$OUT/Part$P"; mkdir -p "$D"
  LIST="$OUT/.list_part$P.txt"; : > "$LIST"
  for i in $(seq $(( (P-1)*10000 )) $(( P*10000 - 1 ))); do
    n=$(printf '%05d' "$i")
    [ -s "$D/$n.png" ] && continue
    printf 'https://huggingface.co/datasets/marcosv/ffhq-dataset/resolve/main/Part%s/%s.png\n  out=%s.png\n' "$P" "$n" "$n" >> "$LIST"
  done
  total=$(grep -c '^https' "$LIST" || true)
  echo "Part$P: $total files to fetch → $D"
  [ "$total" -gt 0 ] || continue
  aria2c -i "$LIST" -d "$D" -j "$JOBS" -x "$CONN" -s "$CONN" -k 1M \
    --file-allocation=none --auto-file-renaming=false --allow-overwrite=true \
    --max-tries=20 --retry-wait=15 --lowest-speed-limit=10K --summary-interval=60 --console-log-level=warn
  echo "Part$P done: $(ls "$D"/*.png 2>/dev/null | wc -l) pngs"
done
