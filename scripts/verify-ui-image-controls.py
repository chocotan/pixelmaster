#!/usr/bin/env python3
"""Isolated native UI checks with saved-parameter and rendered-pixel assertions."""
import colorsys
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "build/runtime/ui-image-controls"
OUT.mkdir(parents=True, exist_ok=True)
if not os.environ.get("PM_IMAGE_XVFB"):
    env = dict(os.environ, PM_IMAGE_XVFB="1")
    sys.exit(sp.call(["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24 -dpi 96", sys.executable, __file__], env=env))
HOME = Path(tempfile.mkdtemp(prefix="home-", dir=OUT))
(HOME / "PixelMaster").mkdir()
chart = Image.new("RGB", (960, 640))
draw = ImageDraw.Draw(chart)
for i, hue in enumerate([0, 30, 60, 120, 180, 240, 275, 320]):
    rgb = tuple(round(v * 255) for v in colorsys.hls_to_rgb(hue / 360, .5, .8))
    draw.rectangle((i * 120, 0, i * 120 + 119, 319), fill=rgb)
for x in range(960):
    value = round(x / 959 * 255)
    draw.line((x, 320, x, 479), fill=(value, value, value))
for y in range(480, 640, 16):
    for x in range(0, 960, 16):
        value = 80 if (x // 16 + y // 16) % 2 else 170
        draw.rectangle((x, y, x + 15, y + 15), fill=(value,) * 3)
chart_path = HOME / "chart.png"
chart.save(chart_path)
project_path = HOME / "PixelMaster/Controls.pmp"
project_path.write_text(json.dumps({"version": 2, "current": 0, "photos": [
    {"path": str(REPO / "example-arw/DSC08947.ARW"), "params": {}},
    {"path": str(chart_path), "params": {}},
]}))
env = dict(os.environ, HOME=str(HOME))
for key in ("PM_HALIDE_WORKER", "ORT_DYLIB_PATH", "PM_MODELS"):
    env.pop(key, None)
# Backend-controlled pixel comparisons are separate from verify-ui-layout.sh's
# cold packaged-launch gate, which never sets an override or prewarms a worker.
if os.environ.get("PM_IMAGE_WORKER"):
    env["PM_HALIDE_WORKER"] = os.environ["PM_IMAGE_WORKER"]
    sp.run([env["PM_HALIDE_WORKER"], "probe"], env=env, check=True, stdout=sp.DEVNULL)
log_path = OUT / "app.log"
log_file = log_path.open("w")
app = sp.Popen([str(REPO / "build/pixelmaster-gpui/pixelmaster-gpui")], cwd=HOME, env=env, stdout=log_file, stderr=sp.STDOUT)
results = []


def command(*args):
    return sp.check_output([str(x) for x in args], text=True)


def log():
    return log_path.read_text(errors="replace")


def wait(predicate, label, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return
        if app.poll() is not None:
            raise AssertionError(f"app exited during {label}")
        time.sleep(.1)
    raise AssertionError(f"timeout: {label}")


def frame_count():
    return log().count("frame edge=4096")


def settle(before):
    expected_epoch = re.findall(r"load source epoch=(\d+)", log())[-1]
    def ready():
        text = log()
        requests = re.findall(r"render request id=(\d+)", text)
        frames = re.findall(r"frame edge=(\d+) [^\n]*epoch=(\d+) request=(\d+)", text)
        settled = sum(edge == "4096" for edge, _, _ in frames)
        return requests and settled > before and frames[-1] == ("4096", expected_epoch, requests[-1])
    wait(ready, "settled frame for current source and latest request")
    time.sleep(.6)
    wait(ready, "latest request remains settled")


def click(x, y):
    command("xdotool", "mousemove", "--window", window, x, y, "click", 1)
    time.sleep(.25)


def shot(name):
    path = OUT / f"{name}.png"
    command("import", "-window", window, path)
    return np.asarray(Image.open(path).convert("RGB"))


def pixels(name):
    previous = None
    stable = 0
    for _ in range(12):
        image = shot(name)
        dims = re.findall(r"frame edge=4096 (\d+)x(\d+)", log())[-1]
        width, height = map(int, dims)
        scale = min(1084 / width, 768 / height)
        w, h = round(width * scale), round(height * scale)
        left, top = 56 + (1084 - w) // 2, 44 + (768 - h) // 2
        current = image[top + 12:top + h - 20, left + 12:left + w - 12].copy()
        stable = stable + 1 if previous is not None and np.array_equal(previous, current) else 0
        if stable >= 2:
            return current
        previous = current
        time.sleep(.25)
    raise AssertionError(f"display pixels did not settle: {name}")


def metric(before, after):
    assert before.shape == after.shape, (before.shape, after.shape)
    return float(np.abs(before.astype(float) - after.astype(float)).mean())


def record(name, **values):
    status = "NO_VISIBLE_CHANGE" if values.get("observable") is False else "PASS"
    results.append(dict(name=name, status=status, **values))
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(status, name, values, flush=True)


def number(y, value):
    before = frame_count()
    click(1360, y - 18)
    command("xdotool", "key", "ctrl+a")
    command("xdotool", "type", "--", str(value))
    command("xdotool", "key", "Return")
    settle(before)


def run_portrait_checks():
    def scroll_panel(direction):
        command("xdotool", "mousemove", "--window", window, 1380, 700, "click", "--repeat", 40, "--delay", 10, direction)
        time.sleep(.3)

    def slider_centers(start=190):
        image = shot("panel-position")
        mask = (image[start:798, 1100:1380].max(axis=2) > 75).sum(axis=1) >= 180
        ys = np.flatnonzero(mask) + start
        groups = np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1)
        return [int(np.mean(group)) for group in groups if len(group) >= 1]

    before = frame_count()
    click(48, 854)
    settle(before)
    active_epoch = re.findall(r"load source epoch=(\d+)", log())[-1]
    wait(lambda: f"analysis sidecars uploaded epoch={active_epoch}" in log(), "portrait analysis and masks", 180)
    time.sleep(2)
    portrait_baseline = pixels("portrait-neutral")
    click(1298, 28)
    ai_fields = [
        ("skinSmooth", 50), ("blemish", 50), ("neutralGrayStereoscopic", 50), ("deoil", 50),
        ("skinTexture", 50), ("skinGlow", 50), ("skinWhiten", 50), ("skinRuddy", 50),
        ("faceBright", 50), ("faceSkinUniform", 50), ("bodySkinUniform", 50),
        ("darkCircle", 50), ("teethWhite", 50), ("eyeBright", 50), ("eyeRed", 50),
        ("faceSlim", 30), ("faceSmall", 30), ("vFace", 30), ("chinLen", 30),
        ("chinSharp", 30), ("eyeSize", 30), ("eyeDist", 30), ("noseSize", 30),
        ("mouthSize", 30), ("mouthWidth", 30),
    ]
    if os.environ.get("PM_ONLY_PORTRAIT"):
        ai_fields = ai_fields[:6]
    for index, (field, value) in enumerate(ai_fields):
        if os.environ.get("PM_GEOMETRY_ONLY") and index < 15:
            continue
        if os.environ.get("PM_ONLY_PORTRAIT"):
            scroll_panel(6)
            ys = slider_centers()
            assert len(ys) >= len(ai_fields), ys
            y = ys[index]
        else:
            scroll_panel(4)
            ys = slider_centers()
            if index < len(ys):
                y = ys[index]
            else:
                scroll_panel(5)
                ys = slider_centers()
                y = ys[index - (len(ai_fields) - len(ys))]
        number(y, value)
        adjusted = pixels(f"portrait-{field}")
        actual = json.loads(project_path.read_text())["photos"][0]["params"][field]
        assert abs(actual - value) < .01, (field, actual, y)
        delta = metric(portrait_baseline, adjusted)
        record(f"portrait-{field}", value=value, image_mae=delta, observable=delta > .001)
        number(y, 0)
        restored = pixels(f"portrait-{field}-reset")
        assert metric(portrait_baseline, restored) < .5, (field, metric(portrait_baseline, restored))


try:
    window = command("timeout", 20, "xdotool", "search", "--sync", "--pid", app.pid).splitlines()[0]
    time.sleep(2)
    click(28, 18)
    click(370, 318)
    wait(lambda: frame_count() > 0, "initial portrait")
    dims = tuple(map(int, re.findall(r"frame edge=4096 (\d+)x(\d+)", log())[-1]))
    assert dims[1] == 4096 and abs(dims[0] / dims[1] - 4688 / 7028) < .001, dims
    record("portrait-aspect", dimensions=dims)
    pixels("01-portrait-aspect")
    before = frame_count()
    click(160, 854)
    settle(before)
    baseline = pixels("02-chart-neutral")
    dims = tuple(map(int, re.findall(r"frame edge=4096 (\d+)x(\d+)", log())[-1]))
    assert abs(dims[0] / dims[1] - 1.5) < .001, dims
    record("landscape-aspect", dimensions=dims)
    if os.environ.get("PM_ONLY_PORTRAIT"):
        run_portrait_checks()
        raise SystemExit(0)

    click(1280, 174)
    shot("03-curve-initial")
    before = frame_count()
    click(1285, 335)
    settle(before)
    time.sleep(.6)
    old = json.loads(project_path.read_text())["photos"][1]["params"]["curves"][0]
    assert len(old) == 3, old
    before = frame_count()
    command("xdotool", "mousemove", "--window", window, 1285, 335, "mousedown", 1)
    for i in range(1, 11):
        command("xdotool", "mousemove", "--window", window, 1285 + i * 3, 335 - i * 5)
        time.sleep(.025)
    command("xdotool", "mouseup", 1)
    settle(before)
    time.sleep(.7)
    new = json.loads(project_path.read_text())["photos"][1]["params"]["curves"][0]
    assert len(new) == 3 and new[1][0] > old[1][0] + .05 and new[1][1] > old[1][1] + .1, (old, new)
    changed = pixels("04-curve-dragged")
    delta = metric(baseline, changed)
    assert delta > 1, delta
    record("curve-drag", before=old, after=new, image_mae=delta)
    before = frame_count()
    command("xdotool", "mousemove", "--window", window, 1315, 285, "click", 3)
    settle(before)
    restored = pixels("05-curve-reset")
    delta = metric(baseline, restored)
    assert delta < .5, delta
    record("curve-delete-restores-image", image_mae=delta)

    click(1380, 174)
    shot("06-hsl")
    # Mixer row positions: 28px component tabs, 8px gaps, 28px rows.
    before = frame_count()
    command("xdotool", "mousemove", "--window", window, 1306, 248, "mousedown", 1)
    started = time.monotonic()
    for i in range(1, 21):
        command("xdotool", "mousemove", "--window", window, 1306 + i * 2, 248 + i % 3)
        time.sleep(.02)
    command("xdotool", "mouseup", 1)
    settle(before)
    elapsed = time.monotonic() - started
    time.sleep(.6)
    hsl = json.loads(project_path.read_text())["photos"][1]["params"]["hsl"]
    assert hsl[0][0] > 0 and all(v == 0 for row in hsl[1:] for v in row), hsl
    assert elapsed < 15, elapsed
    adjusted = pixels("07-hsl-red-drag")
    delta = metric(baseline, adjusted)
    assert delta > .5, delta
    record("hsl-drag-stays-on-red", hsl=hsl, gesture_to_settle_s=elapsed, image_mae=delta)
    number(248, 0)
    restored = pixels("08-hsl-zero")
    assert metric(baseline, restored) < .5
    record("hsl-zero-restores-image", image_mae=metric(baseline, restored))

    def swatch_hls(image, sector):
        x = round(56 + (sector + .5) * 1084 / 8)
        rgb = np.median(image[180:240, x-20:x+20], axis=(0, 1)) / 255
        return colorsys.rgb_to_hls(*rgb)

    neutral_full = shot("09-mixer-baseline")
    if os.environ.get("PM_SKIP_MIXER_MATRIX"):
        print("SKIP full mixer matrix for focused debugging; no completeness claim", flush=True)
    if os.environ.get("PM_ONLY_PORTRAIT"):
        print("SKIP global tone/calibration sweep for focused debugging", flush=True)
    for component, tab_x in (enumerate([1198, 1290, 1382]) if not os.environ.get("PM_SKIP_MIXER_MATRIX") else []):
        click(tab_x, 212)
        for sector in range(8):
            for value in [-100, 100]:
                number(248 + sector * 36, value)
                name = f"mixer-{sector}-{component}-{value}"
                pixels(name)
                full = np.asarray(Image.open(OUT / f"{name}.png").convert("RGB"))
                expected = np.zeros((8, 3))
                expected[sector, component] = value
                actual = json.loads(project_path.read_text())["photos"][1]["params"]["hsl"]
                assert np.array_equal(actual, expected), (sector, component, actual)
                h0, l0, s0 = swatch_hls(neutral_full, sector)
                h1, l1, s1 = swatch_hls(full, sector)
                hue_delta = ((h1 - h0 + .5) % 1 - .5) * 360
                other = (sector + 4) % 8
                remote_delta = np.max(np.abs(np.array(swatch_hls(full, other)) - swatch_hls(neutral_full, other)))
                if component == 0:
                    assert 10 < abs(hue_delta) < 45 and hue_delta * value > 0, (sector, hue_delta)
                elif component == 1:
                    assert (s1 - s0) * value > 1, (sector, s0, s1)
                else:
                    assert (l1 - l0) * value > 1, (sector, l0, l1)
                assert remote_delta < .02, (sector, remote_delta)
                record(f"mixer-{sector}-{component}-{value}", hue_delta_degrees=hue_delta, saturation_delta=s1-s0, lightness_delta=l1-l0, remote_hls_delta=float(remote_delta))
                number(248 + sector * 36, 0)

    click(1198, 174)
    tone_fields = [
        ("exposure", .75), ("contrast", 50), ("brightness", 30),
        ("highlights", -50), ("shadows", 50), ("whites", 50), ("blacks", -50),
        ("texture", 50), ("clarity", 50), ("dehaze", 50),
        ("vibrance", 50), ("saturation", -50), ("kelvin", 9000), ("tint", 50),
    ]
    for index, (field, value) in (enumerate(tone_fields) if not os.environ.get("PM_ONLY_PORTRAIT") else []):
        number(235 + index * 28, value)
        adjusted = pixels(f"tone-{field}")
        actual = json.loads(project_path.read_text())["photos"][1]["params"][field]
        assert abs(actual - value) < .01, (field, actual)
        delta = metric(baseline, adjusted)
        detail_delta = metric(baseline[-150:], adjusted[-150:])
        assert (detail_delta > .05 if field in ("texture", "clarity") else delta > .1), (field, delta, detail_delta)
        record(f"tone-{field}", value=value, image_mae=delta, detail_roi_mae=detail_delta, mean_delta=float(adjusted.mean()-baseline.mean()))
        number(235 + index * 28, 0)
        restored = pixels(f"tone-{field}-reset")
        assert metric(baseline, restored) < .5, (field, metric(baseline, restored))

    def scroll_panel(direction):
        command("xdotool", "mousemove", "--window", window, 1380, 700, "click", "--repeat", 40, "--delay", 10, direction)
        time.sleep(.3)

    def slider_centers(start=190):
        image = shot("panel-position")
        mask = (image[start:798, 1252:1360].min(axis=2) > 210).sum(axis=1) >= 4
        ys = np.flatnonzero(mask) + start
        groups = np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1)
        return [int(np.mean(group)) for group in groups if len(group) >= 3]

    scroll_panel(5)
    ys = slider_centers()[-6:]
    assert len(ys) == 6, ys
    for field, y in (zip(["calibRh", "calibRs", "calibGh", "calibGs", "calibBh", "calibBs"], ys) if not os.environ.get("PM_ONLY_PORTRAIT") else []):
        number(y, 50)
        adjusted = pixels(f"calibration-{field}")
        actual = json.loads(project_path.read_text())["photos"][1]["params"][field]
        assert actual == 50, (field, actual)
        delta = metric(baseline, adjusted)
        assert delta > .1, (field, delta)
        number(y, 0)
        restored = pixels(f"calibration-{field}-reset")
        assert metric(baseline, restored) < .5, field
        record(f"calibration-{field}", image_mae=delta)
    scroll_panel(4)

    run_portrait_checks()
except Exception as error:
    shot("FAIL")
    if os.environ.get("PM_UI_TRACE"):
        for i in range(4):
            time.sleep(1)
            shot(f"diagnostic-after-{i+1}s")
    results.append(dict(name="failure", error=str(error)))
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    raise
finally:
    app.terminate()
    try:
        app.wait(timeout=10)
    except sp.TimeoutExpired:
        app.kill()
        app.wait()
    log_file.close()
