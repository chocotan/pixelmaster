#!/usr/bin/env python3
"""Verify 500% source zoom, visible percentage and docked mask configuration."""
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
env=dict(os.environ,HOME=str(fixture_home),PM_MODELS=str(REPO/"models"),PM_UI_TRACE="1",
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
    snapshot("02-docked-mask-configuration")
    # Close only the list so image zoom operates on the unobscured photo.
    click(1047,118)
    command("xdotool","mousemove",650,410)
    command("xdotool","click","--repeat",100,"--delay",25,4)
    wait(lambda:"view zoom percent=500.00" in text(),"maximum source-relative zoom reaches 500%")
    time.sleep(.7)
    snapshot("03-visible-500-percent")
    command("xdotool","click","--repeat",5,"--delay",25,4)
    snapshot("04-still-capped-500-percent")
    values=[float(v) for v in re.findall(r"view zoom percent=([0-9.]+)",text())]
    assert values and max(values)<=500.01,"zoom cannot exceed 500%"
    command("xdotool","click",5)
    time.sleep(.3)
    values=[float(v) for v in re.findall(r"view zoom percent=([0-9.]+)",text())]
    assert values[-1]<500,"zoom can move down from its maximum"
    snapshot("05-zoom-out-from-limit")
    click(978,750)
    time.sleep(.3)
    snapshot("06-exact-100-percent")
    click(925,750)
    time.sleep(.3)
    click(1420,169)
    time.sleep(.4)
    click(934,186)
    wait(lambda:state().get("active",[False])[0],"create ordinary mask from floating list")
    snapshot("07-floating-list-docked-custom-settings")
    command("xdotool","mousemove",560,550);command("xdotool","mousedown",1)
    command("xdotool","mousemove",590,575);time.sleep(.2);command("xdotool","mouseup",1)
    wait(lambda:len(state()["document"]["slots"][0]["components"])==1,"ordinary mask drawing with docked controls")
    snapshot("08-docked-custom-drawing")
    print("PASS source zoom 500% cap and percent display; floating mask list with docked configuration",flush=True)
finally:
    app.terminate()
    try:app.wait(timeout=10)
    except sp.TimeoutExpired:app.kill();app.wait()
    handle.close()
