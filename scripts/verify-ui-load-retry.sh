#!/usr/bin/env bash
# Exercise a real load failure followed by the visible Retry control.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "${PM_RETRY_XVFB:-0}" != 1 ]]; then
  exec env PM_RETRY_XVFB=1 xvfb-run -a -s '-screen 0 1600x1000x24 -dpi 96' bash "$0"
fi
out="$repo/build/runtime/ui-load-retry"
mkdir -p "$out"
export HOME
HOME="$(mktemp -d "$out/home-XXXXXX")"
unset PM_HALIDE_WORKER ORT_DYLIB_PATH PM_MODELS
node <<'JS'
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(process.env.HOME, 'PixelMaster');
fs.mkdirSync(root);
fs.writeFileSync(path.join(root,'Retry.pmp'), JSON.stringify({version:2,current:0,photos:[{path:path.join(process.env.HOME,'retry-source.ARW'),params:{exposure:0.5}}]}));
JS
cd "$HOME"
"$repo/build/pixelmaster-gpui/pixelmaster-gpui" > "$out/app.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
window="$(timeout 20 xdotool search --sync --pid "$pid" | head -1)"
sleep 3
xdotool key 1
sleep 1
xdotool mousemove --window "$window" 375 317 click 1   # card "打开" link (single click on the card only selects)
for _ in {1..60}; do
  if rg -q 'render error: decode.*retry-source.ARW' "$out/app.log"; then break; fi
  sleep .5
done
rg -q 'render error: decode.*retry-source.ARW' "$out/app.log"
sleep 2
import -window "$window" "$out/01-load-failure.png"
ln -s "$repo/example-arw/DSC08947.ARW" "$HOME/retry-source.ARW"
xdotool mousemove --window "$window" 1080 140 click 1
for _ in {1..120}; do
  if rg -q 'frame edge=4096.*epoch=2' "$out/app.log"; then break; fi
  sleep .5
done
rg -q 'frame edge=4096.*epoch=2' "$out/app.log"
import -window "$window" "$out/02-recovered.png"
printf 'PASS: failed source reloaded by Retry; 4096 frame rendered\n'
