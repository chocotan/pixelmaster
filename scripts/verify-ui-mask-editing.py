#!/usr/bin/env python3
"""Actual existing-only mask list and semantic/custom mask edit acceptance."""
import json,os,re,subprocess as sp,sys,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
if not os.environ.get('PM_MASK_EDIT_XVFB'):
    sys.exit(sp.call(['xvfb-run','-a','-s','-noreset -screen 0 1600x1000x24 -dpi 96',
        'dbus-run-session','--',sys.executable,__file__],env=dict(os.environ,PM_MASK_EDIT_XVFB='1',GDK_BACKEND='x11',WAYLAND_DISPLAY='')))
OUT=Path(os.environ.get('PM_UI_OUT',str(ROOT/'build/runtime/mask-edit-ui')));OUT.mkdir(parents=True,exist_ok=True)
task_home=Path(tempfile.mkdtemp(prefix='home-',dir=OUT));(task_home/'PixelMaster').mkdir()
slots=[{'visible':True,'invert':False,'amount':1.,'components':[]} for _ in range(8)]
slots[0]['components']=[{'operation':'add','geometry':{'kind':'radial','center':[.5,.5],'radii':[.2,.2],'feather':.5,'density':1.}}]
names=['径向蒙版']+[f'蒙版 {i+1}' for i in range(1,8)]
state={'version':1,'document':{'version':1,'slots':slots},'names':names,'active':[True]+[False]*7,
    'selectedSlot':0,'selectedComponent':None,'overlay':False}
bank=[0.]*1320;bank[3*12]=.4;bank[102*12]=.5
project=task_home/'PixelMaster/MaskEditing.pmp'
project.write_text(json.dumps({'version':2,'current':0,'photos':[{'path':str(ROOT/'example-arw/DSC08947.ARW'),
    'params':{'ltAdjustmentBank':bank,'localMasks':{'1:3':{'ltExposure':.4},'customDocument':state}}}]}))
env=dict(os.environ,HOME=str(task_home),PM_UI_TRACE='1',PM_HALIDE_WORKER_LOG='1',ZED_DEVICE_ID='0x2702',
    PM_MODELS=str(ROOT/'models'),PM_HALIDE_WORKER=str(ROOT/'build/backend-workers-v34/pm-halide-worker-cuda'),
    ORT_DYLIB_PATH=str(ROOT/'build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0'))
sp.run(['xrdb','-merge'],input='Xft.dpi: 96\n',text=True,check=True)
handle=(OUT/'app.log').open('w')
app=sp.Popen([str(ROOT/'build/pixelmaster-gpui-mask-editing/pixelmaster-gpui')],cwd=task_home,env=env,stdout=handle,stderr=sp.STDOUT)
def command(*args):return sp.check_output([str(a) for a in args],text=True)
def text():return (OUT/'app.log').read_text(errors='replace')
def wait(predicate,label,seconds=120):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        assert app.poll() is None,'app exited: '+label
        assert 'render error:' not in text() and 'GPU error during frame' not in text(),text()[-3000:]
        if predicate():return
        time.sleep(.1)
    raise AssertionError('timeout: '+label)
def click(x,y):
    command('xdotool','mousemove',x,y);command('xdotool','click',1);time.sleep(.3)
def shot(name):
    command('xdotool','mousemove',50,50);time.sleep(.3)
    path=OUT/(name+'.png');command('import','-window','root',path)
    return np.asarray(Image.open(path).convert('RGB'))
def params():return json.loads(project.read_text())['photos'][0]['params']
def state():return params()['localMasks']['customDocument']
def count():return sum(state()['active'])
def menu(row,action):
    click(1051,155+34*row)
    shot(f'menu-{row}-{action}')
    # Popup anchored at action button's lower edge; same seven actions each row.
    click(1100,190+34*row+28*action)
def draw(x,y):
    command('xdotool','mousemove',x,y);command('xdotool','mousedown',1)
    command('xdotool','mousemove',x+35,y+20);command('xdotool','mouseup',1)
try:
    command('timeout',20,'xdotool','search','--sync','--pid',app.pid);time.sleep(2);click(370,317)
    wait(lambda:'analysis sidecars uploaded epoch=1' in text(),'actual AI analysis')
    time.sleep(2)
    click(1420,169)
    baseline=shot('01-existing-masks-only')
    if os.environ.get('PM_MASK_EDIT_INSPECT'):
        (OUT/'ready.json').write_text(json.dumps({'display':os.environ['DISPLAY'],'pid':app.pid,'project':str(project)}))
        wait(lambda:(OUT/'stop').exists(),'inspection closed',600)
    else:
        click(880,189)
        wait(lambda:state()['overlay'],'selected custom mask range enabled')
        time.sleep(1)
        shown=shot('02-selected-mask-range')
        delta=shown[180:660,470:760].astype(float)-baseline[180:660,470:760].astype(float)
        assert (delta[:,:,0]-delta[:,:,1]).mean()>1,'selected mask must show actual red coverage on photograph'
        menu(1,3);wait(lambda:count()==2,'copy mask')
        assert state()['document']['slots'][0]['components']==state()['document']['slots'][1]['components']
        assert params()['ltAdjustmentBank'][103*12]==.5,'copy retains local adjustment'
        menu(1,4);wait(lambda:count()==3,'copy and invert')
        assert state()['document']['slots'][2]['invert']
        assert params()['ltAdjustmentBank'][104*12]==.5,'copy-invert retains local adjustment'
        shot('03-copied-inverted-mask')
        menu(1,1);draw(520,500)
        wait(lambda:len(state()['document']['slots'][0]['components'])==2,'add region')
        assert state()['document']['slots'][0]['components'][-1]['operation']=='add'
        menu(1,2);draw(550,530)
        wait(lambda:len(state()['document']['slots'][0]['components'])==3,'subtract region')
        assert state()['document']['slots'][0]['components'][-1]['operation']=='subtract'
        menu(1,5);wait(lambda:state()['document']['slots'][0]['invert'],'invert original')
        menu(1,2);draw(530,510)
        wait(lambda:len(state()['document']['slots'][0]['components'])==5,'subtract after inversion')
        assert state()['document']['slots'][0]['components'][-2]['geometry']['kind']=='invert-previous'
        shot('04-add-subtract-inverted-coverage')
        menu(0,4);wait(lambda:count()==4,'copy AI face and invert')
        assert state()['document']['slots'][3]['components'][0]['geometry']=={'kind':'semantic','mask':0,'semantic':3}
        assert state()['document']['slots'][3]['invert']
        assert abs(params()['ltAdjustmentBank'][105*12]-.4)<1e-6,'AI copy retains local adjustment'
        shot('05-ai-face-copy-inverted')
        menu(0,2);wait(lambda:count()==5 and '1:3' not in params()['localMasks'],'edit AI face into composed mask')
        assert state()['selectedSlot']==4,'AI edit must select the new composed mask before drawing'
        assert params()['ltAdjustmentBank'][3*12]==0,'moved AI source must not double apply adjustment'
        assert abs(params()['ltAdjustmentBank'][106*12]-.4)<1e-6,'moved AI mask retains adjustment'
        draw(650,330)
        wait(lambda:len(state()['document']['slots'][4]['components'])==2,'subtract region from AI face')
        assert state()['document']['slots'][4]['components'][-1]['operation']=='subtract'
        shot('06-ai-face-region-editing')
        # Source AI entry is gone; first row is now the original custom slot.
        menu(0,6);wait(lambda:count()==4 and not state()['active'][0],'delete original mask')
        shot('07-delete-mask')
        command('xdotool','key','ctrl+z')
        wait(lambda:state()['active'][0],'Undo mask deletion')
        shot('08-undo-delete')
        print('PASS existing-only list; range; custom and AI copy/invert; add/subtract; delete/Undo',flush=True)
finally:
    app.terminate()
    try:app.wait(timeout=10)
    except sp.TimeoutExpired:app.kill();app.wait()
    handle.close()
