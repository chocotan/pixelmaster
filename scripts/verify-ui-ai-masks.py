#!/usr/bin/env python3
"""Verify retained AI mask entry, semantic coverage and local exposure in Xvfb."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
import time

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if not os.environ.get("PM_AI_MASK_XVFB"):
    sys.exit(sp.call([
        "xvfb-run", "-a", "-s", "-noreset -screen 0 1600x1000x24 -dpi 96",
        "dbus-run-session", "--", sys.executable, __file__,
    ], env=dict(os.environ, PM_AI_MASK_XVFB="1", GDK_BACKEND="x11", WAYLAND_DISPLAY="")))

OUT = Path(os.environ.get("PM_UI_OUT", str(REPO / "build/runtime/ai-mask-ui")))
OUT.mkdir(parents=True, exist_ok=True)
fixture_home = Path(tempfile.mkdtemp(prefix="home-", dir=OUT))
(fixture_home / "PixelMaster").mkdir()
source = Path(os.environ.get("PM_AI_MASK_RAW", str(REPO / "example-arw/DSC08947.ARW"))).resolve()
assert source.is_file(), "PM_AI_MASK_RAW must name a real photo with a visible face"
project = fixture_home / "PixelMaster/AI-mask-regression.pmp"
project.write_text(json.dumps({"version": 2, "current": 0, "photos": [{"path": str(source), "params": {}}]}))
binary = Path(os.environ.get("PM_UI_BINARY", str(REPO / "build/pixelmaster-gpui-ai-mask-fixed/pixelmaster-gpui")))
env = dict(os.environ, HOME=str(fixture_home), PM_MODELS=str(REPO / "models"))
if os.environ.get("PM_UI_IMAGE_WORKER"):
    env["PM_HALIDE_WORKER"] = os.environ["PM_UI_IMAGE_WORKER"]
if not env.get("ORT_DYLIB_PATH"):
    env["ORT_DYLIB_PATH"] = str(REPO / "build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0")
sp.run(["xrdb", "-merge"], input="Xft.dpi: 96\n", text=True, check=True)
log = OUT / "app.log"
log_handle = log.open("w")
app = sp.Popen([str(binary)], cwd=fixture_home, env=env, stdout=log_handle, stderr=sp.STDOUT)


def command(*args):
    return sp.check_output([str(arg) for arg in args], text=True)


def text():
    return log.read_text(errors="replace")


def wait(predicate, label, seconds=120):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        contents = text()
        assert "GPU error during frame" not in contents, "GPUI GPU failure invalidates screenshot checks"
        assert "render error:" not in contents, contents[-2500:]
        assert app.poll() is None, "application exited during " + label
        if predicate():
            return
        time.sleep(.1)
    raise AssertionError("timeout: " + label)


def click(x, y):
    command("xdotool", "mousemove", x, y)
    command("xdotool", "click", 1)
    time.sleep(.4)


def screenshot(name):
    path = OUT / (name + ".png")
    command("import", "-window", "root", path)
    return np.asarray(Image.open(path).convert("RGB"))[114:711, 464:817].astype(float)


def select(semantic, x, y):
    before = text().count(f"local overlay mask=0 semantic={semantic}")
    click(x, y)
    command("xdotool", "mousemove", 900, 600)
    wait(lambda: text().count(f"local overlay mask=0 semantic={semantic}") > before,
         f"semantic {semantic} selected")
    time.sleep(.5)


try:
    command("timeout", 20, "xdotool", "search", "--sync", "--pid", app.pid)
    time.sleep(2)
    click(370, 317)
    wait(lambda: "analysis sidecars uploaded epoch=1" in text(), "real model analysis", 150)
    click(1420, 169)
    time.sleep(1)
    screenshot("01-ai-panel")
    click(1047, 118)  # Close only the list; configuration remains in the inspector.
    select(3, 1280, 354)
    baseline = screenshot("02-face-overlay-off")
    click(1230, 501)
    time.sleep(1)
    overlay = screenshot("03-face-overlay-on")
    assert np.abs(overlay - baseline).max() > 5, "face semantic overlay must show actual coverage"
    click(1230, 501)
    click(1360, 573)
    command("xdotool", "key", "ctrl+a")
    command("xdotool", "type", "--", "1.0")
    command("xdotool", "key", "Return")
    wait(lambda: json.loads(project.read_text())["photos"][0]["params"].get("ltAdjustmentBank", [0] * 1320)[36] == 1,
         "face exposure persisted in original record 3")
    request = re.findall(r"render request id=(\d+)", text())[-1]
    wait(lambda: re.search(r"frame edge=4096 [^\n]*epoch=1 request=" + request + r"(?:\s|$)", text()),
         "face exposure completed frame")
    time.sleep(.5)
    adjusted = screenshot("04-face-exposure")
    assert np.abs(adjusted - baseline).max() > 5, "face exposure must change photo pixels"
    click(1240, 315)
    wait(lambda: "local overlay mask=1 semantic=0" in text(), "background region")
    screenshot("05-background-region")
    click(1420, 169)
    click(934, 186)
    time.sleep(.8)
    screenshot("06-custom-inspector-and-shared-list")
    click(820, 186)
    time.sleep(.8)
    screenshot("07-ai-panel-return")
    assert "GPU error during frame" not in text(), "GPUI GPU failure invalidates screenshots"
    print("PASS retained AI face overlay/exposure/background and shared mask list with docked settings", flush=True)
finally:
    app.terminate()
    try:
        app.wait(timeout=10)
    except sp.TimeoutExpired:
        app.kill()
        app.wait()
    log_handle.close()
