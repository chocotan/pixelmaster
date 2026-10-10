#!/usr/bin/env python3
"""Project, viewer, masks, curves and export workflows against the native app."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO = Path(__file__).resolve().parents[1]
SCALE = int(os.environ.get("PM_UI_SCALE", "1"))
HOST = os.environ.get("PM_UI_HOST") == "1"
if not HOST and not os.environ.get("PM_FLOW_XVFB"):
    sys.exit(sp.call(["xvfb-run", "-a", "-s", f"-noreset -screen 0 {1600*SCALE}x{1000*SCALE}x24 -dpi 96", sys.executable, __file__], env=dict(os.environ, PM_FLOW_XVFB="1")))
if not HOST:
    sp.run(["xrdb", "-merge"], input=f"Xft.dpi: {96*SCALE}\n", text=True, check=True)
OUT = REPO / "build/runtime/ui-workflows"
OUT.mkdir(parents=True, exist_ok=True)
HOME = Path(tempfile.mkdtemp(prefix="home-", dir=OUT))
(HOME / "PixelMaster").mkdir()
image = Image.new("RGB", (512, 512))
draw = ImageDraw.Draw(image)
for x in range(512):
    v = round(40 + x / 511 * 180)
    draw.line((x, 0, x, 511), fill=(v, v, v))
draw.ellipse((166, 166, 346, 346), fill=(255, 0, 255))
source = HOME / "features.png"
image.save(source)
image.save(HOME / "added.png")
project = HOME / "PixelMaster/Workflow.pmp"
project.write_text(json.dumps({"version":2,"current":1,"photos":[
    {"path":str(REPO / "example-arw/DSC08947.ARW"),"params":{}},
    {"path":str(source),"params":{}},
]}))
if os.environ.get("PM_EXPORT_ONLY"):
    fixture=json.loads(project.read_text())
    fixture["photos"][0]["params"]={"ltCurveActive":[0,0,0,1]+[0]*106}
    project.write_text(json.dumps(fixture))
env = dict(os.environ, HOME=str(HOME))
for key in ["PM_HALIDE_WORKER", "ORT_DYLIB_PATH", "PM_MODELS"]:
    env.pop(key, None)
if os.environ.get("PM_IMAGE_WORKER"):
    env["PM_HALIDE_WORKER"] = os.environ["PM_IMAGE_WORKER"]
    sp.run([env["PM_HALIDE_WORKER"], "probe"], env=env, check=True, stdout=sp.DEVNULL)
log_path = OUT / "app.log"
log_handle = log_path.open("w")
app = sp.Popen([str(REPO / "build/pixelmaster-gpui/pixelmaster-gpui")], cwd=HOME, env=env, stdout=log_handle, stderr=sp.STDOUT)
results = []


def cmd(*args):
    return sp.check_output([str(v) for v in args], text=True)


def text():
    return log_path.read_text(errors="replace")


def wait(predicate, label, seconds=120):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate(): return
        if app.poll() is not None: raise AssertionError(f"app exited: {label}")
        time.sleep(.1)
    raise AssertionError(f"timeout: {label}")


def move(x, y):
    cmd("xdotool", "mousemove", "--window", window, round(x*SCALE), round(y*SCALE))


def click(x, y):
    move(x, y)
    cmd("xdotool", "click", 1)
    time.sleep(.3)


def settled():
    def ready():
        t = text()
        epoch = re.findall(r"load source epoch=(\d+)", t)
        requests = re.findall(r"render request id=(\d+)", t)
        frames = re.findall(r"frame edge=(\d+) [^\n]*epoch=(\d+) request=(\d+)", t)
        return epoch and requests and frames and frames[-1] == ("4096", epoch[-1], requests[-1])
    wait(ready, "latest final frame")
    time.sleep(.4)
    wait(ready, "final frame remains current")


def snapshot(name):
    native = OUT / f"{name}-native.png"
    cmd("import", "-window", "root", native)
    geometry = cmd("xdotool", "getwindowgeometry", "--shell", window)
    values = dict(line.split("=", 1) for line in geometry.splitlines() if "=" in line)
    x, y = int(values["X"]), int(values["Y"])
    img = Image.open(native).convert("RGB").crop((x, y, x + 1440*SCALE, y + 900*SCALE))
    assert img.size == (1440*SCALE, 900*SCALE), img.size
    if SCALE != 1: img = img.resize((1440,900), Image.Resampling.LANCZOS)
    img.save(OUT / f"{name}.png")
    return np.asarray(img)


def picture(name):
    old = None
    stable = 0
    for _ in range(15):
        p = snapshot(name)[44:812,56:1140].copy()
        p[:50,1000:] = (22,24,29)
        p[700:,900:] = (22,24,29)
        stable = stable + 1 if old is not None and np.array_equal(old,p) else 0
        if stable >= 2: return p
        old = p
        time.sleep(.25)
    raise AssertionError(f"picture never settled: {name}")


def mae(a,b): return float(np.abs(a.astype(float)-b.astype(float)).mean())


def check(name, **data):
    results.append(dict(name=name, status="PASS", **data))
    (OUT / "results.json").write_text(json.dumps(results,indent=2))
    print("PASS",name,data,flush=True)


def number(y, value):
    old = len(re.findall(r"render request id=",text()))
    click(1400,y)
    cmd("xdotool","key","ctrl+a")
    cmd("xdotool","type","--",str(value))
    cmd("xdotool","key","Return")
    wait(lambda:len(re.findall(r"render request id=",text()))>old,"numeric request")
    settled()


def circle(p):
    ys,xs=np.where((p[:,:,0]>220)&(p[:,:,1]<40)&(p[:,:,2]>220))
    return (int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max()))


def rows(start=300):
    p=snapshot("locate-controls")
    ys=np.flatnonzero((p[start:798,1252:1360].min(2)>210).sum(1)>=4)+start
    groups=np.split(ys,np.flatnonzero(np.diff(ys)>1)+1)
    return [int(np.mean(g)) for g in groups if len(g)>=3]


def export():
    previous=text().count("export complete index=1")
    click(28,150)
    click(1360,84)
    wait(lambda:text().count("export complete index=1")>previous or "export failed:" in text(),"two JPEG exports",180)
    assert "export failed:" not in text(), re.findall(r"export failed:.*",text())
    time.sleep(1)
    return HOME / "PixelMaster/exports/Workflow"


try:
    window=cmd("timeout",20,"xdotool","search","--sync","--pid",app.pid).splitlines()[0]
    time.sleep(2)
    click(28,18)
    click(180,200)
    settled()
    if os.environ.get("PM_EXPORT_ONLY"):
        output=export()
        check("export-only", output=str(output))
        sys.exit(0)
    baseline=picture("01-neutral")
    box=circle(baseline)
    assert abs((box[2]-box[0])-(box[3]-box[1]))<=2,box
    move(600,400)
    cmd("xdotool","click","--repeat",2,"--delay",50,4)
    enlarged=picture("02-zoom")
    big=circle(enlarged)
    assert big[2]-big[0]>(box[2]-box[0])*1.1 and abs((big[2]-big[0])-(big[3]-big[1]))<=2,(box,big)
    move(600,400)
    cmd("xdotool","mousedown",1)
    move(640,400)
    cmd("xdotool","mouseup",1)
    shifted=circle(picture("03-pan"))
    assert abs(shifted[0]-big[0]-40)<=2,(big,shifted)
    check("zoom-and-pan-preserve-circle",fit=box,zoom=big,pan=shifted)
    click(48,854)
    settled()
    click(160,854)
    settled()
    assert mae(baseline,picture("04-fit-reset"))<.2
    check("source-switch-resets-view")

    click(1280,174)
    for channel,x in enumerate([1185,1255,1325,1395]):
        click(x,210)
        click(1285,335)
        move(1285,335)
        time.sleep(.4)
        cmd("xdotool","mousedown",1)
        move(1300,290)
        cmd("xdotool","mouseup",1)
        settled()
        changed=picture(f"curve-{channel}")
        delta=mae(baseline,changed)
        assert delta>.1,(channel,delta)
        if channel:
            other=[c for c in range(3) if c!=channel-1]
            assert np.abs(baseline[:,:,other].astype(float)-changed[:,:,other]).max()<=2
        move(1300,290)
        cmd("xdotool","click",3)
        settled()
        assert mae(baseline,picture(f"curve-{channel}-reset"))<.2
        check(f"curve-channel-{channel}",image_mae=delta)
    click(1185,210)
    click(1285,290)
    settled()
    modified=picture("05-curve-modified")
    move(1105,68)
    cmd("xdotool","mousedown",1)
    settled()
    assert mae(baseline,picture("06-compare-original"))<.2
    cmd("xdotool","mouseup",1)
    settled()
    assert mae(modified,picture("07-compare-restored"))<.2
    check("compare-bypasses-curves-and-restores")
    move(1285,290)
    cmd("xdotool","click",3)
    settled()
    click(1198,174)
    number(235,.75)
    expected=picture("08-exposure")
    before=text().count("compare start")
    click(1400,235)
    cmd("xdotool","key","ctrl+a")
    cmd("xdotool","type","5")
    cmd("xdotool","key","backslash")
    cmd("xdotool","key","Escape")
    assert text().count("compare start")==before
    assert mae(expected,picture("09-input-escape"))<.2
    number(235,0)
    check("input-escape-and-shortcut-guard")

    click(48,854)
    settled()
    epoch=re.findall(r"load source epoch=(\d+)",text())[-1]
    wait(lambda:f"analysis sidecars uploaded epoch={epoch}" in text(),"semantic masks",180)
    time.sleep(1)
    raw=picture("10-raw-baseline")
    click(28,106)
    click(1350,20)
    ys=rows()
    assert len(ys)==12,ys
    overlay_y=ys[0]-72
    click(1360,overlay_y)
    wait(lambda:"local overlay mask=0 semantic=0" in text(),"person overlay")
    person=picture("11-person-mask")
    assert mae(raw,person)>.1
    click(1216,136)
    wait(lambda:"local overlay mask=0 semantic=1" in text(),"clothes overlay")
    clothes=picture("12-clothes-mask")
    click(1320,136)
    wait(lambda:"local overlay mask=0 semantic=3" in text(),"face overlay")
    face=picture("13-face-mask")
    face_pixels=np.max(np.abs(raw.astype(float)-face.astype(float)),2)>1
    clothes_pixels=np.max(np.abs(raw.astype(float)-clothes.astype(float)),2)>1
    assert 10<face_pixels.sum()<clothes_pixels.sum(),(face_pixels.sum(),clothes_pixels.sum())
    click(1360,overlay_y)
    assert mae(raw,picture("14-mask-off"))<.2
    check("semantic-overlay-selection",face_pixels=int(face_pixels.sum()),clothes_pixels=int(clothes_pixels.sum()))
    ys=rows()
    allowed=np.asarray(Image.fromarray((face_pixels*255).astype('uint8')).filter(ImageFilter.MaxFilter(9)))>0
    for index,value in enumerate([.75,40,20,-40,40,40,-40,40,40,40,40,-40]):
        number(ys[index],value)
        adjusted=picture(f"local-{index}")
        delta=np.abs(adjusted.astype(float)-raw.astype(float))
        params=json.loads(project.read_text())["photos"][0]["params"]
        assert abs(params['ltAdjustmentBank'][3*12+index]-value)<.01
        assert delta.sum()>0,index
        assert delta[~allowed].mean()<.1,(index,delta[~allowed].mean())
        number(ys[index],0)
        assert mae(raw,picture(f"local-{index}-reset"))<.2,index
        check(f"local-control-{index}",image_mae=float(delta.mean()),outside_mae=float(delta[~allowed].mean()))
    click(1380,ys[0]-36)
    curve_y=ys[0]+124
    click(1285,curve_y)
    move(1285,curve_y)
    time.sleep(.4)
    cmd("xdotool","mousedown",1)
    move(1310,curve_y-35)
    cmd("xdotool","mouseup",1)
    settled()
    local_curve=picture("15-local-curve")
    assert mae(raw,local_curve)>.001
    move(1310,curve_y-35)
    cmd("xdotool","click",3)
    settled()
    assert mae(raw,picture("16-local-curve-reset"))<.2
    check("local-curve-without-other-adjustments",image_mae=mae(raw,local_curve))

    click(160,854)
    settled()
    output=export()
    neutral_export=np.asarray(Image.open(output/'0000-DSC08947.jpg').convert('RGB').resize((468,703),Image.Resampling.LANCZOS)).copy()
    assert Image.open(output/'0000-DSC08947.jpg').size==(4688,7028)
    assert Image.open(output/'0001-features.jpg').size==(512,512)
    click(28,106)
    click(48,854)
    settled()
    click(1218,20)
    move(1380,700)
    cmd("xdotool","click","--repeat",40,"--delay",10,4)
    time.sleep(.3)
    number(rows(190)[6],50)
    white=picture("17-whiten-preview")
    assert mae(raw,white)>.1
    click(160,854)
    settled()
    output=export()
    changed_export=np.asarray(Image.open(output/'0000-DSC08947.jpg').convert('RGB').resize((468,703),Image.Resampling.LANCZOS))
    delta=mae(neutral_export,changed_export)
    assert delta>.5,delta
    check("export-preserves-noncurrent-photo-ai",jpeg_mae=delta,raw_dimensions=[4688,7028])
    progress=snapshot("18-export-complete")
    green=(progress[:,:,1]>100)&(progress[:,:,0]<100)&(progress[:,:,2]<160)
    assert int(green.sum(axis=1).max())>1000
    check("export-progress-fills-track")

    click(28,18)
    old=set((HOME/'PixelMaster').glob('*.pmp'))
    click(1360,84)
    wait(lambda:len(set((HOME/'PixelMaster').glob('*.pmp'))-old)==1,"new project")
    created=(set((HOME/'PixelMaster').glob('*.pmp'))-old).pop()
    click(28,62)
    time.sleep(1)
    blank=picture("19-empty-project")
    assert np.mean(np.all(blank==(22,24,29),axis=2))>.95
    click(28,18)
    click(260,264)
    click(260,264)
    wait(lambda:not created.exists(),"delete project")
    time.sleep(1)
    assert not created.exists() and project.exists()
    check("create-clears-view-and-delete-does-not-resurrect")
except Exception as error:
    snapshot("FAIL")
    results.append(dict(name="failure",status="FAIL",error=str(error)))
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
    raise
finally:
    app.terminate()
    try: app.wait(timeout=10)
    except sp.TimeoutExpired:
        app.kill()
        app.wait()
    log_handle.close()
