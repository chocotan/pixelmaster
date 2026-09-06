#!/usr/bin/env bash
# PixelMaster gpui full UI smoke: Xvfb + xdotool + screenshot and artifact assertions.
# The host uses Xft.dpi=192, so gpui scale=2: every physical coordinate below is
# logical coordinate * 2 (window 1440x900 logical -> 2880x1800 physical at +2+0).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
raw="${1:-$repo_root/example-arw/DSC08947.ARW}"
out_dir="$repo_root/build/runtime/ui-smoke"
log="$out_dir/app.log"
mkdir -p "$out_dir"
: >"$log"

[[ -f "$raw" ]] || { echo "FAIL: RAW not found: $raw" >&2; exit 2; }
test_project="$HOME/PixelMaster/test.pmp"
[[ -f "$test_project" ]] || { echo "FAIL: test project not found: $test_project" >&2; exit 2; }
[[ "$(jq '.photos | length' "$test_project")" == 3 ]] || { echo "FAIL: test project must contain 3 photos" >&2; exit 2; }
for cmd in Xvfb xdotool import compare cargo jq file identify; do
  command -v "$cmd" >/dev/null || { echo "FAIL: missing $cmd" >&2; exit 2; }
done

XVFB_DISPLAY=99
pkill -f 'target/debug/pixelmaster-gpui' 2>/dev/null || true
if ! DISPLAY=:$XVFB_DISPLAY xdpyinfo >/dev/null 2>&1; then
  Xvfb :$XVFB_DISPLAY -screen 0 3200x2000x24 >/dev/null 2>&1 &
  sleep 2
fi
export DISPLAY=:$XVFB_DISPLAY

cleanup() { pkill -f 'target/debug/pixelmaster-gpui' 2>/dev/null || true; }
trap cleanup EXIT

cargo build --manifest-path "$repo_root/gpui/Cargo.toml" 2>>"$log"
export PM_HALIDE_WORKER="${PM_HALIDE_WORKER:-$repo_root/build/backend-workers-v24/pm-halide-worker-cuda}"
export ORT_DYLIB_PATH="${ORT_DYLIB_PATH:-$repo_root/build/onnxruntime-gpu/lib/libonnxruntime.so}"
( cd "$repo_root/gpui" && nohup ./target/debug/pixelmaster-gpui "$raw" >>"$log" 2>&1 & )
sleep 14

frames() { grep -acE 'frame edge' "$log" || true; }
count_log() { grep -acF "$1" "$log" || true; }
fail() { echo "FAIL: $*" >&2; exit 1; }
shot() { import -window root "$out_dir/$1.png"; [[ -s "$out_dir/$1.png" ]] || fail "empty screenshot: $1"; }
wait_log() {
  local needle="$1" seconds="${2:-30}" i
  for ((i=0; i<seconds*4; i++)); do
    grep -aFq "$needle" "$log" && return 0
    sleep .25
  done
  fail "log did not contain: $needle"
}
assert_new_frame() {
  local label="$1" before="$2" after i
  for ((i=0; i<80; i++)); do
    after=$(frames)
    (( after > before )) && { echo "PASS [$label] frames $before -> $after"; return 0; }
    sleep .25
  done
  fail "$label produced no new frame ($before -> $after)"
}

[[ "$(frames)" -ge 2 ]] || wait_log 'frame edge' 20

# --- 1. Develop initial: inspector + canvas + histogram. ---
shot 01-develop
printf 'PASS [develop initial] screenshot\n'
# Hold the canvas compare control long enough to exercise default-frame and restore paths.
compare_before=$(count_log 'compare start')
xdotool mousemove 2200 108 mousedown 1
wait_log 'compare start' 5
(( $(count_log 'compare start') > compare_before )) || fail 'compare did not submit default frame'
xdotool mouseup 1
wait_log 'compare end' 5
printf 'PASS [before/after compare] default frame submitted and restored\n'

# --- 2. Curve editor: tab y=344 physical (logical 172); plot x=2307..2859,
#     y=451..893 physical (logical plot bounds are roughly x=1154..1429,y=226..446). ---
xdotool mousemove 2520 344 click 1
sleep 1
shot 02-curve
curve_before=$(count_log 'set_curve channel=0')
# logical (1250,350) -> physical (2500,700): add an interior point.
xdotool mousemove 2500 700 click 1
wait_log 'set_curve channel=0 points=3' 5
curve_after_add=$(count_log 'set_curve channel=0')
(( curve_after_add > curve_before )) || fail 'curve add did not write points'
# Drag the new point: logical (1250,350) -> (1300,300), physical (2600,600).
xdotool mousemove 2500 700 mousedown 1
xdotool mousemove 2600 600
xdotool mouseup 1
wait_log 'set_curve channel=0 points=3' 5
curve_after_drag=$(count_log 'set_curve channel=0')
(( curve_after_drag > curve_after_add )) || fail 'curve drag did not write points'
# Right-click the dragged point to delete it; endpoints remain protected.
xdotool mousemove 2600 600 click 3
wait_log 'set_curve channel=0 points=2' 5
shot 03-curve-edited
printf 'PASS [curve add/drag/right-delete] set_curve points 2 -> 3 -> 2\n'

# --- 3. HSL sector: tab y=344 physical; chart row 3 around y=620 physical.
#     Drag logical x=1250 -> 1325 (physical x=2500 -> 2650). ---
xdotool mousemove 2712 344 click 1
sleep .5
shot 04-hsl
hsl_before=$(frames)
xdotool mousemove 2500 620 mousedown 1
for _ in 1 2 3 4 5; do xdotool mousemove_relative -- 30 0; sleep .05; done
xdotool mouseup 1
wait_log 'hsl write' 5
assert_new_frame 'HSL sector writeback' "$hsl_before"
shot 05-hsl-dragged

# --- 4. Numeric text editing: exposure value area x=2810,y=472 physical
#     (logical x=1405,y=236). Enter path must apply +1.50. ---
xdotool mousemove 2360 344 click 1
sleep .5
text_before=$(frames)
sleep .5
xdotool mousemove 2810 472 click 1
xdotool key ctrl+a
xdotool type --delay 80 '1.5'
xdotool key Return
wait_log 'param applied field=曝光 value=1.50' 5
assert_new_frame 'exposure numeric Enter' "$text_before"
shot 06-exposure-1p50
# Esc path: an uncommitted 2.5 must neither render nor replace +1.50.
esc_before=$(frames)
sleep .5
xdotool mousemove 2810 472 click 1
xdotool key ctrl+a
xdotool type --delay 80 '2.5'
xdotool key Escape
sleep 1
[[ "$(frames)" == "$esc_before" ]] || fail 'exposure Escape unexpectedly rendered'
! grep -aFq 'param applied field=曝光 value=2.50' "$log" || fail 'exposure Escape committed value'
shot 07-exposure-esc-cancel
printf 'PASS [numeric text Enter/Esc] +1.50 committed, 2.50 canceled\n'
# Double-click the exposure track; capture phase owns the second click before Slider seeks.
xdotool mousemove 2550 472 click 1
sleep .2
xdotool mousemove 2550 472 click 1
wait_log 'slider reset label=曝光 value=+0.00' 5
[[ "$(count_log 'slider reset label=曝光 value=+0.00')" -ge 1 ]] || fail 'exposure double-click reset value was not +0.00'
printf 'PASS [slider double-click reset] 曝光 value=+0.00\n'

# --- 5. AI portrait sliders: rail A center logical (20,106) -> physical (40,212).
#     Skin Smooth first row center is physical y=326; Keep Texture third row is y=438.
#     The init log is the UI's displayed default source value. ---
xdotool mousemove 40 212 click 1
sleep 1
wait_log 'slider init label=质感保留 value=50' 5
shot 08-ai-portrait
ai_before=$(frames)
xdotool mousemove 2550 326 mousedown 1
for _ in 1 2 3 4 5; do xdotool mousemove_relative -- 25 0; sleep .05; done
xdotool mouseup 1
assert_new_frame 'AI 磨皮 slider' "$ai_before"
printf 'PASS [AI 质感保留 default] value=50\n'
shot 09-ai-skin-smooth

# --- 6. Analysis + mask overlay: wait for face sidecar, then local tab and toggle.
#     Local tab physical x=2700,y=28; overlay row center is approximately y=540.
wait_log 'sidecar upload face_mask_rgba' 90
xdotool mousemove 2700 28 click 1
sleep 1
shot 10-local-tone
# Select mask group 2 (physical x=2500,y=190) and semantic sector (x=2700,y=240).
xdotool mousemove 2500 190 click 1
xdotool mousemove 2700 240 click 1
sleep .5
# Drag local exposure row, whose first row center is physical y=686.
local_before=$(frames)
xdotool mousemove 2550 686 mousedown 1
for _ in 1 2 3 4; do xdotool mousemove_relative -- 30 0; sleep .05; done
xdotool mouseup 1
assert_new_frame 'local tone slider' "$local_before"
wait_log 'param applied field=曝光' 5
sleep 3
shot 11-local-tone-dragged
printf 'PASS [local tone mask/semantic + slider] params writeback and frame\n'
# Default is photo: overlay off. Toggle on, require a pixel-visible change, toggle off and
# require restoration. Both coordinates are the same logical control -> physical (2700,540).
xdotool mousemove 2700 540 click 1
sleep 1
shot 12-mask-on
xdotool mousemove 2700 540 click 1
sleep 1
shot 13-mask-off
on_diff=$(compare -metric AE "$out_dir/11-local-tone-dragged.png" "$out_dir/12-mask-on.png" null: 2>&1 || true)
off_diff=$(compare -metric AE "$out_dir/11-local-tone-dragged.png" "$out_dir/13-mask-off.png" null: 2>&1 || true)
awk '$1 + 0 > 1000 { found=1 } END { exit(found ? 0 : 1) }' <<<"$on_diff" || fail "mask toggle did not change photo pixels (diff=$on_diff)"
awk '$1 + 0 < 1000 { found=1 } END { exit(found ? 0 : 1) }' <<<"$off_diff" || fail "mask off did not restore photo (diff=$off_diff)"
wait_log 'mask overlay enabled=false' 5
printf 'PASS [mask overlay] photo -> mask -> photo (pixel diff on=%s off=%s)\n' "$on_diff" "$off_diff"

# --- 7. Project flow: Library rail (logical 20,20 -> physical 40,40), create project,
#     verify a new ~/PixelMaster/*.pmp has version 2, then open test.pmp. ---
before_projects=$(find "$HOME/PixelMaster" -maxdepth 1 -type f -name '*.pmp' | wc -l)
xdotool mousemove 40 40 click 1
sleep 1
shot 14-library
# New Project button is at logical ~1070,85 -> physical ~2140,170.
projects_after_click="$before_projects"
for new_x in 2140 2100 2200; do
  xdotool mousemove "$new_x" 170 click 1
  sleep 1
  projects_after_click=$(find "$HOME/PixelMaster" -maxdepth 1 -type f -name '*.pmp' | wc -l)
  (( projects_after_click > before_projects )) && break
done
after_projects="$projects_after_click"
(( after_projects > before_projects )) || fail 'new project did not create .pmp'
new_project=$(find "$HOME/PixelMaster" -maxdepth 1 -type f -name '*.pmp' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
[[ "$(jq -r '.version' "$new_project")" == 2 ]] || fail "new project version is not 2: $new_project"
printf 'PASS [new project] %s version=2\n' "$new_project"
shot 15-library-after-create
# Gallery is sorted by mtime. Find test.pmp's possible card range; card centers are
# logical (166+232*c,198+168*r) -> physical (332+464*c,396+336*r).
rank=0
while read -r _mtime path; do
  [[ "$path" == "$test_project" ]] && break
  rank=$((rank + 1))
done < <(find "$HOME/PixelMaster" -maxdepth 1 -type f -name '*.pmp' -printf '%T@ %p\n' | sort -nr)
[[ "$rank" -lt 100 ]] || fail 'test.pmp not present in gallery ordering'
load_before=$(count_log "path=$test_project")
found_test=0
for card_index in $(seq 0 "$rank"); do
  card_col=$((card_index % 4)); card_row=$((card_index / 4))
  card_x=$((332 + 464 * card_col)); card_y=$((396 + 336 * card_row))
  xdotool mousemove "$card_x" "$card_y" click 1
  for ((i=0; i<20; i++)); do
    if (( $(count_log "path=$test_project") > load_before )); then found_test=1; break 2; fi
    sleep .25
  done
done
(( found_test == 1 )) || fail 'test project card did not load'
wait_log 'filmstrip photos=3' 10
printf 'PASS [open test project] 3 photos loaded\n'

# --- 8. Filmstrip source switch + export. Filmstrip second item center is logical x=164,
#     y=856 -> physical (328,1712). Develop rail is physical (40,122). ---
xdotool mousemove 40 122 click 1
sleep 2
shot 14-test-develop-before-switch
second_path=$(jq -r '.photos[1].path' "$test_project")
source_before=$(count_log "path=$second_path")
frame_before_switch=$(frames)
xdotool mousemove 328 1712 click 1
for ((i=0; i<80; i++)); do
  (( $(count_log "path=$second_path") > source_before )) && break
  sleep .25
done
(( $(count_log "path=$second_path") > source_before )) || fail 'second filmstrip thumbnail did not switch source'
source_epoch=$(grep -a "load source.*path=$second_path" "$log" | tail -1 | sed -E 's/.*epoch=([0-9]+).*/\1/')
[[ -n "$source_epoch" ]] || fail 'second source epoch missing'
assert_new_frame 'filmstrip second source render' "$frame_before_switch"
latest_frame=$(grep -a 'frame edge' "$log" | tail -1)
grep -q "epoch=$source_epoch" <<<"$latest_frame" || fail "frame epoch crossed source boundary: $latest_frame"
shot 15-test-develop-second
printf 'PASS [filmstrip] thumbnail 2 selected source=%s epoch=%s\n' "$second_path" "$source_epoch"

# Export rail physical center (40,297); Export button logical ~1070,85 -> physical ~2140,170.
export_root="$HOME/PixelMaster/exports/test"
export_marker="$out_dir/export-start.marker"
touch "$export_marker"
return_load_before=$(count_log "path=$second_path")
xdotool mousemove 40 297 click 1
sleep 1
xdotool mousemove 2140 170 click 1
wait_log 'export complete index=2' 120
for i in 0 1 2; do
  input=$(jq -r ".photos[$i].path" "$test_project")
  stem="${input##*/}"; stem="${stem%.*}"
  output="$export_root/$(printf '%04d' "$i")-$stem.jpg"
  [[ -f "$output" && "$output" -nt "$export_marker" ]] || fail "missing fresh export: $output"
  file_type=$(file -b "$output")
  grep -q 'JPEG image data' <<<"$file_type" || fail "not JPEG: $output ($file_type)"
  source_size=$(identify -format '%wx%h' "$input")
  if [[ "${input##*.}" =~ ^(ARW|RAF|CR2|CR3|DNG)$ ]]; then
    expected_size="${source_size#*x}x${source_size%x*}"
  else
    expected_size="$source_size"
  fi
  actual_size=$(identify -format '%wx%h' "$output")
  [[ "$actual_size" == "$expected_size" ]] || fail "wrong export size $output: $actual_size != $expected_size"
  printf 'PASS [export %d] JPEG %s size=%s\n' "$i" "$output" "$actual_size"
done
# Export completion reloads the source that was current before export. Return Develop,
# assert that source path and epoch remain the selected second photo, not export output.
develop_before_return=$(count_log "path=$second_path")
xdotool mousemove 40 122 click 1
sleep 3
shot 16-develop-after-export
(( $(count_log "path=$second_path") > return_load_before )) || fail 'export did not reload current photo'
! grep -aEq "load source.*path=$export_root" "$log" || fail 'export output became Develop source'
returned_epoch=$(grep -a "load source.*path=$second_path" "$log" | tail -1 | sed -E 's/.*epoch=([0-9]+).*/\1/')
returned_frame=$(grep -a 'frame edge' "$log" | tail -1)
grep -q "epoch=$returned_epoch" <<<"$returned_frame" || fail "post-export frame epoch mismatch: $returned_frame"
printf 'PASS [export -> Develop regression] current photo retained path=%s epoch=%s\n' "$second_path" "$returned_epoch"

printf 'PASS: ui-smoke full coverage screenshots in %s (final frames %s)\n' "$out_dir" "$(frames)"
