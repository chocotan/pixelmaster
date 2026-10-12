#!/usr/bin/env python3
"""Exercise the single editable mask popup with real AI masks and brush geometry."""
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

REPO=Path(__file__).resolve().parents[1]
if not os.environ.get("PM_UNIFIED_XVFB"):
    sys.exit(sp.call(["xvfb-run","-a","-s","-noreset -screen 0 1600x1000x24 -dpi 96",
        "dbus-run-session","--",sys.executable,__file__],env=dict(os.environ,PM_UNIFIED_XVFB="1",GDK_BACKEND="x11",WAYLAND_DISPLAY="")))
OUT=Path(os.environ.get("PM_UI_OUT",str(REPO/"build/runtime/unified-mask-ui")));OUT.mkdir(parents=True,exist_ok=True)
fixture_home=Path(tempfile.mkdtemp(prefix="home-",dir=OUT));(fixture_home/"PixelMaster").mkdir()
project=fixture_home/"PixelMaster/Masks.pmp"
project.write_text(json.dumps({"version":2,"current":0,"photos":[{"path":str(REPO/"example-arw/DSC08947.ARW"),"params":{}}]}))
binary=os.environ.get("PM_UI_BINARY",str(REPO/"gpui/target/release/pixelmaster-gpui"))
env=dict(os.environ,HOME=str(fixture_home),PM_MODELS=str(REPO/"models"),
    PM_HALIDE_WORKER=os.environ.get("PM_UI_IMAGE_WORKER",str(REPO/"build/backend-workers-v28-final/pm-halide-worker-cuda")),
    ORT_DYLIB_PATH=str(REPO/"build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0"))
sp.run(["xrdb","-merge"],input="Xft.dpi: 96\n",text=True,check=True)
log=OUT/"app.log";handle=log.open("w")
app=sp.Popen([binary],cwd=fixture_home,env=env,stdout=handle,stderr=sp.STDOUT)
def command(*args):return sp.check_output([str(a) for a in args],text=True)
def text():return log.read_text(errors="replace")
def wait(predicate,label,seconds=120):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        content=text()
        assert "GPU error during frame" not in content,"GPU error invalidates UI check"
        assert "render error:" not in content,content[-2000:]
        assert app.poll() is None,"app exited: "+label
        if predicate():return
        time.sleep(.1)
    raise AssertionError("timeout: "+label)
def click(x,y):
    command("xdotool","mousemove",x,y);command("xdotool","click",1);time.sleep(.4)
def snapshot(name):
    path=OUT/(name+".png");command("import","-window","root",path)
    return np.asarray(Image.open(path).convert("RGB")).astype(float)
def state():return json.loads(project.read_text())["photos"][0]["params"].get("localMasks",{}).get("customDocument",{})
try:
    command("timeout",20,"xdotool","search","--sync","--pid",app.pid);time.sleep(2)
    click(370,317)
    wait(lambda:"analysis sidecars uploaded epoch=1" in text(),"actual model analysis",150)
    click(1420,169);time.sleep(.8);snapshot("01-one-mask-popup")
    click(907,359);command("xdotool","mousemove",430,650)
    wait(lambda:"local overlay mask=0 semantic=3" in text(),"AI face selected")
    baseline=snapshot("02-ai-face-off")
    click(900,505);time.sleep(.6);overlay=snapshot("03-ai-face-overlay")
    photo=lambda a:a[114:711,464:718,:3]
    assert np.abs(photo(overlay)-photo(baseline)).max()>5,"AI face overlay must affect visible photo pixels"
    click(900,505);click(1090,575)
    command("xdotool","key","ctrl+a");command("xdotool","type","--","1.0");command("xdotool","key","Return")
    wait(lambda:json.loads(project.read_text())["photos"][0]["params"].get("ltAdjustmentBank",[0]*1320)[36]==1,"AI exposure saved from popup")
    request=re.findall(r"render request id=(\d+)",text())[-1]
    wait(lambda:re.search(r"frame edge=4096 [^\n]*epoch=1 request="+request+r"(?:\s|$)",text()),"AI exposure completed frame")
    time.sleep(.4);adjusted=snapshot("04-popup-ai-exposure")
    assert np.abs(photo(adjusted)-photo(baseline)).max()>5,"AI exposure must change visible pixels"
    click(879,188)
    wait(lambda:state().get("active",[False])[0],"ordinary brush created in same popup")
    command("xdotool","mousemove",530,550);command("xdotool","mousedown",1)
    command("xdotool","mousemove",570,575);time.sleep(.3);command("xdotool","mouseup",1)
    wait(lambda:len(state()["document"]["slots"][0]["components"])==1,"draw brush with popup open")
    snapshot("05-ai-and-brush-shared-list")
    click(755,188);time.sleep(.4)
    unfocused=snapshot("06-before-keyboard-focus")[96:750,718:1118,:3]
    before=np.abs(unfocused-[242,204,115]).max(2)<12
    found=False
    for index in range(12):
        command("xdotool","key","Tab");time.sleep(.15)
        focus=snapshot(f"06-keyboard-focus-{index}")[96:750,718:1118,:3]
        bright=np.abs(focus-[242,204,115]).max(2)<12
        if (bright & ~before).sum()>20:
            found=True
            break
    assert found,"Tab focus must produce a new visible ring in the exact theme color"
    print("PASS unified popup: AI face editing/pixels, brush creation/drawing, shared list and visible keyboard focus",flush=True)
finally:
    app.terminate()
    try:app.wait(timeout=10)
    except sp.TimeoutExpired:app.kill();app.wait()
    handle.close()
