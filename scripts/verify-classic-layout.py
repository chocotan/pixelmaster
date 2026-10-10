#!/usr/bin/env python3
"""Classic layout native smoke, isolated HOME. No model or worker overrides by default."""
import json, os, re, subprocess as sp, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SCALE=int(os.environ.get('PM_UI_SCALE','1'))
if not os.environ.get('PM_CLASSIC_XVFB'):
    sys.exit(sp.call(['xvfb-run','-a','-s',f'-noreset -screen 0 {1600*SCALE}x{1000*SCALE}x24 -dpi 96',sys.executable,__file__],env=dict(os.environ,PM_CLASSIC_XVFB='1')))
sp.run(['xrdb','-merge'],input=f'Xft.dpi: {96*SCALE}\n',text=True,check=True)
OUT=Path(os.environ.get('PM_UI_OUT',ROOT/f'build/runtime/classic-{SCALE}x'));OUT.mkdir(parents=True,exist_ok=True)
HOME=Path(tempfile.mkdtemp(prefix='home-',dir=OUT));(HOME/'PixelMaster').mkdir()
sample=HOME/'sample.png';Image.new('RGB',(320,240),(120,160,190)).save(sample)
for i in range(60):
    file=HOME/f'PixelMaster/Project-{i+1:03}.pmp'
    photos=[{'path':str(ROOT/'example-arw/DSC08947.ARW'),'params':{}} for _ in range(24)] if i==0 else ([{'path':str(sample),'params':{}} for _ in range(2)] if i==1 else [])
    file.write_text(json.dumps({'version':2,'current':0 if photos else -1,'photos':photos}))
    os.utime(file,(1800000000-i,1800000000-i))
project=HOME/'PixelMaster/Project-001.pmp'
env=dict(os.environ,HOME=str(HOME))
for key in ['PM_HALIDE_WORKER','ORT_DYLIB_PATH','PM_MODELS']:env.pop(key,None)
if os.environ.get('PM_CLASSIC_NO_AI'):
    env['ORT_DYLIB_PATH']=str(HOME/'disabled-for-ui-contract.so')
if os.environ.get('PM_CLASSIC_WORKER'):
    env['PM_HALIDE_WORKER']=os.environ['PM_CLASSIC_WORKER']
    sp.run([env['PM_HALIDE_WORKER'],'probe'],env=env,check=True,stdout=sp.DEVNULL)
logfile=(OUT/'app.log').open('w')
app=sp.Popen([os.environ.get('PM_UI_BIN',str(ROOT/'build/pixelmaster-gpui/pixelmaster-gpui'))],env=env,cwd=HOME,stdout=logfile,stderr=sp.STDOUT)
results=[]
def cmd(*a):return sp.check_output(list(map(str,a)),text=True)
def log():return (OUT/'app.log').read_text(errors='replace')
def wait(fn,label,seconds=90):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if fn():return
        if app.poll() is not None:raise AssertionError('app exited: '+label)
        time.sleep(.15)
    raise AssertionError('timeout: '+label)
def click(x,y):
    cmd('xdotool','mousemove','--window',window,round(x*SCALE),round(y*SCALE),'click',1);time.sleep(.4)
def move(x,y):cmd('xdotool','mousemove','--window',window,round(x*SCALE),round(y*SCALE))
def key(k):cmd('xdotool','key',k);time.sleep(.3)
def settled():
    def done():
        t=log();e=re.findall(r'load source epoch=(\d+)',t);r=re.findall(r'render request id=(\d+)',t)
        f=re.findall(r'frame edge=(\d+).*?epoch=(\d+) request=(\d+)',t)
        return e and r and f and f[-1]==('4096',e[-1],r[-1])
    wait(done,'final current frame');time.sleep(.7);wait(done,'final frame still current')
def shot(name):
    previous=None;stable=0
    for _ in range(16):
        cmd('import','-window',window,OUT/(name+'.png'))
        p=Image.open(OUT/(name+'.png')).convert('RGB')
        assert p.size==(1440*SCALE,900*SCALE),p.size
        pixels=np.asarray(p.resize((1440,900),Image.Resampling.LANCZOS))
        crop=pixels[120:700,495:872]
        stable=stable+1 if previous is not None and np.array_equal(previous,crop) else 0
        if stable>=3:return pixels
        previous=crop.copy();time.sleep(.3)
    raise AssertionError('display did not stabilize: '+name)
def record(name,**d):
    results.append(dict(name=name,**d));(OUT/'results.json').write_text(json.dumps(results,indent=2));print('PASS',name,d,flush=True)
try:
    window=cmd('timeout',20,'xdotool','search','--sync','--pid',app.pid).splitlines()[0]
    time.sleep(2);key('1');lib=shot('01-library')
    # Library must not carry the editor shell: no filmstrip, no image toolbar, no inspector.
    assert np.all(lib[860,700]==[48,48,48]) and np.all(lib[750,1300]==[48,48,48]), 'library shows editor chrome'
    requests_before=log().count('render request id=')
    click(120,121);time.sleep(.5)      # sidebar single click = select only
    key('F8');key('backslash');click(1090,749);time.sleep(.5)
    assert log().count('render request id=')==requests_before, 'library shortcuts drove the hidden canvas'
    assert 'load source' not in log(), 'selecting a project loaded a photo'
    record('library-selection-does-not-edit')
    click(375,317)                     # card "打开" enters develop
    settled();shot('02-develop')
    if os.environ.get('PM_CLASSIC_CAPTURE_ONLY'):sys.exit(0)
    record('classic-shell-and-source',frame=re.findall(r'frame edge=4096 (\d+x\d+)',log())[-1])
    p=shot('02-develop')
    assert np.all(p[120,300]==[30,30,30])
    assert np.all(p[500,1135]==[43,43,43])
    before=log().count('render request id=')
    click(1400,455);key('ctrl+a');cmd('xdotool','type','0.75');key('Return')
    wait(lambda:log().count('render request id=')>before,'exposure submitted');settled()
    wait(lambda:json.loads(project.read_text())['photos'][0]['params'].get('exposure')==.75,'exposure persisted')
    shot('03-exposure')
    record('numeric-input-and-persistence',exposure=.75)
    click(1390,749);settled()
    wait(lambda:json.loads(project.read_text())['photos'][0]['params']['exposure']==0,'reset persisted')
    record('photo-reset')
    click(1160,270)
    click(1175,308)
    shot('04-curve-open')
    if os.environ.get('PM_CLASSIC_SECTION_CAPTURE'):sys.exit(0)
    baseline=shot('04-curve-open')[120:700,495:872].astype(float)
    click(1284,476);settled()
    time.sleep(.4);move(1284,476);before_drag_frames=log().count('frame edge=');cmd('xdotool','mousedown',1)
    for i in range(1,11):move(1284+i*3,476-i*4);time.sleep(.08)
    wait(lambda:log().count('frame edge=')>before_drag_frames,'sharp frame while mouse remains down')
    assert set(re.findall(r'frame edge=(\d+)',log()))=={'4096'}, 'interaction displayed a lower-resolution draft'
    cmd('xdotool','mouseup',1);settled()
    wait(lambda:len(json.loads(project.read_text())['photos'][0]['params']['curves'][0])==3,'curve saved')
    points=json.loads(project.read_text())['photos'][0]['params']['curves'][0]
    assert points[1][0]>.58 and points[1][1]>.65,points
    changed=shot('05-curve-drag')[120:700,495:872].astype(float)
    assert np.abs(changed-baseline).mean()>1
    record('curve-drag-in-disclosure',point=points[1],mae=float(np.abs(changed-baseline).mean()))
    move(298,750);cmd('xdotool','mousedown',1);settled()
    original=shot('06-before-after')[120:700,495:872].astype(float)
    cmd('xdotool','mouseup',1);settled()
    assert np.abs(original-baseline).mean()<1.5, 'compare did not show the original'   # tooltip + resample noise at 2x
    record('toolbar-compare-restores-original')
    move(1314,436);cmd('xdotool','click',3);settled()
    click(1160,308);click(1160,344);shot('07-hsl-open')
    if os.environ.get('PM_CLASSIC_HSL_CAPTURE'):sys.exit(0)
    click(1400,421);key('ctrl+a');cmd('xdotool','type','60');key('Return');settled()
    wait(lambda:json.loads(project.read_text())['photos'][0]['params']['hsl'][0][0]==60,'HSL saved')
    before=shot('08-hsl-edited')
    record('hsl-numeric-in-disclosure',value=60)
    key('F7');key('F8');hidden=shot('09-panels-hidden')
    assert np.all(hidden[400,20]==[30,30,30]) and np.all(hidden[400,1420]==[30,30,30])
    assert json.loads(project.read_text())['photos'][0]['params']['hsl'][0][0]==60
    key('F7');key('F8');shot('10-panels-restored')
    record('panel-collapse-keeps-parameters')
    click(1390,749);settled()
    click(1284,230);shot('11-portrait')
    click(1400,480 if os.environ.get('PM_CLASSIC_NO_AI') else 390);key('ctrl+a');cmd('xdotool','type','40');key('Return');settled()
    shot('12-portrait-edited')
    if os.environ.get('PM_CLASSIC_PORTRAIT_CAPTURE'):sys.exit(0)
    wait(lambda:json.loads(project.read_text())['photos'][0]['params']['skinSmooth']==40,'portrait value')
    click(1390,749);settled()
    click(1330,230);shot('13-local')
    record('portrait-and-local-tools')
    move(600,854);cmd('xdotool','click','--repeat',80,'--delay',15,5);time.sleep(.5)
    click(1380,854);settled()
    wait(lambda:json.loads(project.read_text())['current']==23,'last photo selection')
    shot('14-filmstrip-end');record('filmstrip-last-photo',current=23)
    key('F6');shot('15-filmstrip-hidden');key('F6')
    click(1090,749);actual=shot('16-actual-size');click(1035,749);fit=shot('17-fit')
    assert not np.all(actual[400,300]==[30,30,30]), '100% did not enlarge photo'
    assert np.all(fit[400,300]==[30,30,30]), 'fit did not restore canvas margins'
    record('film-collapse-and-fit-controls')
    key('1');move(680,430);cmd('xdotool','click','--repeat',100,'--delay',10,5);time.sleep(.5)
    shot('18-gallery-bottom')
    if os.environ.get('PM_CLASSIC_GALLERY_CAPTURE'):sys.exit(0)
    click(1300,780)                    # card 60 single click selects
    time.sleep(.4);sel=shot('18b-gallery-selected')
    assert not np.all(sel[700,1350]==sel[700,1120]), 'selected card not highlighted'
    cmd('xdotool','click','--repeat',2,'--delay',80,1)    # double click opens
    wait(lambda:'gallery open path='+str(HOME/'PixelMaster/Project-060.pmp') in log(),'last project open')
    assert json.loads(project.read_text())['current']==23
    record('gallery-select-then-open',project=60)
    key('4');exp=shot('19-export')
    assert np.all(exp[860,700]==[25,25,25]), 'export shows filmstrip'
    click(120,151)                     # export sidebar: choose Project-002 as batch target (edited project stays 060)
    time.sleep(.5);click(1350,135)
    wait(lambda:'export complete index=1' in log() or 'export failed:' in log(),'batch export',120)
    assert 'export failed:' not in log()
    outputs=list((HOME/'PixelMaster/exports/Project-002').glob('*.jpg'))
    assert len(outputs)==2 and all(Image.open(p).size==(320,240) for p in outputs),outputs
    shot('20-export-done')
    click(120,181);time.sleep(.5);shot('21-export-other-target')   # choose project 3 as next target; batch stays project 2
    assert json.loads((HOME/'PixelMaster/Project-060.pmp').read_text())['photos']==[], 'export touched the edited project'
    record('export-through-classic-layout',files=2,target_independent_of_editor=True)
    key('1');move(680,430);cmd('xdotool','click','--repeat',100,'--delay',10,4);time.sleep(.5)
    move(680,430);cmd('xdotool','click','--repeat',100,'--delay',10,5);time.sleep(.5)
    right=(1300,780)
    move(*right);cmd('xdotool','click',3);time.sleep(.4)
    shot('22-right-click-delete-confirm')
    cmd('xdotool','click',3);time.sleep(1)
    assert not (HOME/'PixelMaster/Project-060.pmp').exists(), 'right-click delete did not remove the project'
    record('gallery-right-click-delete',project=60)
    assert 'GPU error during frame' not in log() and 'canvas paint failed' not in log()
finally:
    if app.poll() is None:
        app.terminate()
        try:app.wait(timeout=10)
        except sp.TimeoutExpired:app.kill();app.wait()
    logfile.close()
