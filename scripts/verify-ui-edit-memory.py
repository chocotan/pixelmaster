#!/usr/bin/env python3
"""Measure resident VRAM after GPU analysis and exercise retained edit controls."""
import json,os,re,subprocess as sp,sys,tempfile,threading,time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
if not os.environ.get('PM_EDIT_MEMORY_XVFB'):
    sys.exit(sp.call(['xvfb-run','-a','-s','-noreset -screen 0 1600x1000x24 -dpi 96',
        'dbus-run-session','--',sys.executable,__file__],env=dict(os.environ,
        PM_EDIT_MEMORY_XVFB='1',GDK_BACKEND='x11',WAYLAND_DISPLAY='')))
OUT=Path(os.environ.get('PM_UI_OUT',str(ROOT/'build/runtime/lightcraft-memory-ui-v29')))
OUT.mkdir(parents=True,exist_ok=True)
task_home=Path(tempfile.mkdtemp(prefix='home-',dir=OUT))
(task_home/'PixelMaster').mkdir()
raw=ROOT/'example-arw/DSC08947.ARW'
second=task_home/'second.ARW';second.symlink_to(raw)
project=task_home/'PixelMaster/EditMemory.pmp'
project.write_text(json.dumps({'version':2,'current':0,'photos':[
    {'path':str(path),'params':{}} for path in (raw,second)]}))
env=dict(os.environ,HOME=str(task_home),PM_UI_TRACE='1',PM_HALIDE_WORKER_LOG='1',ZED_DEVICE_ID='0x2702',
    PM_MODELS=str(ROOT/'models'),
    PM_HALIDE_WORKER=os.environ.get('PM_UI_IMAGE_WORKER',str(ROOT/'build/backend-workers-v29/pm-halide-worker-cuda')),
    ORT_DYLIB_PATH=str(ROOT/'build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0'))
assert 'PM_AI_CPU' not in env,'GPU analysis is required for this memory regression'
sp.run(['xrdb','-merge'],input='Xft.dpi: 96\n',text=True,check=True)
handle=(OUT/'app.log').open('w')
app=sp.Popen([os.environ.get('PM_UI_BINARY',str(ROOT/'build/pixelmaster-gpui-lightcraft-memory/pixelmaster-gpui'))],
    cwd=task_home,env=env,stdout=handle,stderr=sp.STDOUT)
samples=[];done=threading.Event()
def command(*args):return sp.check_output([str(a) for a in args],text=True)
def content():return (OUT/'app.log').read_text(errors='replace')
def gpu_memory():
    # Include graphics-only contexts on a different GPU from CUDA inference.
    rows=re.findall(r'^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+[CG+]+\s+.*?\s+(\d+)MiB\s+\|',command('nvidia-smi'),re.M)
    usage={}
    for pid,mib in rows:usage[int(pid)]=usage.get(int(pid),0)+int(mib)
    worker=0
    for pid,mib in usage.items():
        try:
            status=Path(f'/proc/{pid}/status').read_text()
            if re.search(r'^PPid:\s+'+str(app.pid)+r'\s*$',status,re.M):worker+=mib
        except FileNotFoundError:pass
    return {'main_mib':usage.get(app.pid,0),'worker_mib':worker}
def memory():return gpu_memory()['main_mib']
def sample():
    while not done.is_set():
        try:samples.append({'elapsed':round(time.monotonic()-started,2),**gpu_memory()})
        except (ValueError,sp.SubprocessError):pass
        done.wait(.5)
def wait(predicate,label,seconds=150):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        text=content()
        assert app.poll() is None,'app exited: '+label
        assert 'render error:' not in text and 'GPU error during frame' not in text,text[-3000:]
        if predicate():return
        time.sleep(.1)
    raise AssertionError('timeout: '+label)
def click(x,y):
    command('xdotool','mousemove',x,y);command('xdotool','click',1);time.sleep(.25)
def screenshot(name):
    command('xdotool','mousemove',50,50)
    time.sleep(.2)
    path=OUT/(name+'.png');command('import','-window','root',path)
    return np.asarray(Image.open(path).convert('RGB'))
def params(index=0):return json.loads(project.read_text())['photos'][index]['params']
def settled():
    text=content()
    ids=re.findall(r'render request id=(\d+)',text)
    if not ids:return False
    # Applying AI sidecars reuses the current request id. Ignore earlier frames
    # carrying that id from before this analysis was published.
    text=text[max(text.rfind('analysis sidecars uploaded'),text.rfind('render request id=')):]
    results=re.findall(r'frame edge=.*gpu_ms=([0-9.]+).*request='+ids[-1]+r'\b',text)
    displayed=re.findall(r'canvas render frame=.*gpu_ms=Some\(([0-9.]+)\)',text)
    return bool(results and displayed and abs(float(results[-1])-float(displayed[-1]))<.02)
started=time.monotonic();sampler=threading.Thread(target=sample,daemon=True);sampler.start()
try:
    command('timeout',20,'xdotool','search','--sync','--pid',app.pid);time.sleep(2)
    click(370,317)
    wait(lambda:'analysis sidecars uploaded epoch=1' in content(),'first GPU analysis')
    wait(settled,'first complete preview')
    idle_first=memory()
    assert 0<idle_first<2048,f'GPU analysis sessions must release idle VRAM; main={idle_first}MiB'
    # Three seconds is the fixed upstream idle reclamation interval; allow the
    # serialized native readback to finish before measuring retained device data.
    wait(lambda:content().rfind('idle GPU-cache reclaimed')>max(content().rfind('frame edge='),content().rfind('analysis sidecars uploaded')),
         'upstream three-second idle reclamation')
    idle_first_worker=gpu_memory()['worker_mib']
    assert idle_first_worker<1024,f'worker source/cache allocations remain resident: {idle_first_worker}MiB'
    screenshot('01-reduced-memory-basic-edits')
    click(1160,265);click(1150,307)
    baseline=screenshot('02-retained-edit-groups')
    click(1170,378)
    screenshot('03-mixer-hue-colors')
    click(1240,422);screenshot('04-mixer-saturation-colors')
    click(1340,422);screenshot('05-mixer-luminance-colors')
    click(1170,378);click(1170,414)
    neutral=screenshot('06-three-upstream-wheels')
    command('xdotool','mousemove',1242,510);command('xdotool','mousedown',1)
    command('xdotool','mousemove',1270,490);command('xdotool','mouseup',1)
    wait(lambda:params().get('colorGrading',[[0,0,0]]*4)[1][1]>50,'grading gesture persisted')
    wait(settled,'grading pixels')
    adjusted=screenshot('07-grading-pixel-effect')
    delta=np.abs(adjusted[115:710,464:862].astype(float)-neutral[115:710,464:862].astype(float)).mean()
    assert delta>1,f'grading must change actual photo pixels: delta={delta}'
    command('xdotool','mousemove',1242,510);command('xdotool','click','--repeat',2,'--delay',120,1)
    wait(lambda:params()['colorGrading'][1][:2]==[0,0],'double click wheel reset')
    wait(settled,'grading reset pixels')
    restored=screenshot('08-wheel-reset')
    assert np.array_equal(restored[115:710,464:862],neutral[115:710,464:862]),'wheel reset exact photo restore'
    click(1420,126);screenshot('09-upstream-crop-panel')
    click(1230,275);screenshot('10-aspect-dropdown')
    click(1230,367)
    command('xdotool','mousemove',650,412);command('xdotool','key','Return')
    wait(lambda:params()['crop']['aspect']['kind']=='square','square crop persists on Enter')
    wait(settled,'square crop pixels')
    screenshot('11-square-crop-complete')
    click(1420,126)
    wait(settled,'full source displayed for crop editing')
    # A drag outside the crop frame rotates around the image centre.
    command('xdotool','mousemove',1030,400);command('xdotool','mousedown',1)
    command('xdotool','mousemove',1025,445);command('xdotool','mouseup',1)
    screenshot('12-outside-drag-rotation')
    command('xdotool','key','Escape')
    wait(lambda:abs(params()['crop']['straighten'])>1,'Esc preserves crop rotation')
    wait(settled,'rotated crop pixels')
    screenshot('13-rotation-complete')
    click(155,847)
    wait(lambda:'analysis sidecars uploaded epoch=2' in content(),'second GPU analysis')
    wait(settled,'second complete preview')
    idle_second=memory()
    assert idle_second<2048,f'second analysis must release VRAM; main={idle_second}MiB'
    click(65,847)
    wait(lambda:'analysis sidecars uploaded epoch=3' in content(),'return GPU analysis')
    wait(settled,'return preview')
    idle_return=memory()
    assert idle_return<2048,f'repeated analysis must stay bounded; main={idle_return}MiB'
    screenshot('14-photo-return-bounded-memory')
    report={'main_idle_mib':[idle_first,idle_second,idle_return],
        'worker_first_idle_mib':idle_first_worker,
        'worker_peak_mib':max(s['worker_mib'] for s in samples),
        'main_peak_mib':max(s['main_mib'] for s in samples),'grading_photo_delta':float(delta),'samples':samples}
    (OUT/'memory-report.json').write_text(json.dumps(report,indent=2))
    print('PASS GPU analysis releases sessions; main idle MiB:',report['main_idle_mib'],
          'peak:',report['main_peak_mib'],'grading photo delta:',delta,flush=True)
finally:
    done.set();sampler.join(timeout=2)
    (OUT/'memory-samples.json').write_text(json.dumps(samples,indent=2))
    app.terminate()
    try:app.wait(timeout=10)
    except sp.TimeoutExpired:app.kill();app.wait()
    handle.close()
