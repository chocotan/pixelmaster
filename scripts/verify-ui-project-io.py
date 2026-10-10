#!/usr/bin/env python3
"""Real desktop portal import and project-target regression, isolated project HOME."""
import json, os, re, subprocess as sp, tempfile, time
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'build/runtime/ui-project-io';OUT.mkdir(parents=True,exist_ok=True)
HOME=Path(tempfile.mkdtemp(prefix='home-',dir=OUT));(HOME/'PixelMaster').mkdir()
source=HOME/'photo.png';Image.new('RGB',(320,240),(100,150,200)).save(source)
a=HOME/'PixelMaster/A.pmp';b=HOME/'PixelMaster/B.pmp'
a.write_text(json.dumps({'version':2,'current':0,'photos':[{'path':str(source),'params':{}}]}))
b.write_text(json.dumps({'version':2,'current':-1,'photos':[]}))
os.utime(a,(1800000002,1800000002));os.utime(b,(1800000001,1800000001))
env=dict(os.environ,HOME=str(HOME))
for k in ['PM_HALIDE_WORKER','ORT_DYLIB_PATH','PM_MODELS']:env.pop(k,None)
handle=(OUT/'app.log').open('w')
app=sp.Popen([str(ROOT/'build/pixelmaster-gpui/pixelmaster-gpui')],env=env,cwd=HOME,stdout=handle,stderr=sp.STDOUT)
def run(*args):return sp.check_output(list(map(str,args)),text=True)
def wait(fn,timeout=45):
 end=time.monotonic()+timeout
 while time.monotonic()<end:
  if fn():return
  time.sleep(.15)
 raise AssertionError('timed out')
def log():return (OUT/'app.log').read_text(errors='replace')
def click(x,y):run('xdotool','mousemove','--window',window,int(x*scale),int(y*scale),'click',1);time.sleep(.4)
try:
 window=run('timeout',20,'xdotool','search','--sync','--onlyvisible','--pid',app.pid).splitlines()[0]
 geometry=run('xdotool','getwindowgeometry','--shell',window)
 scale=int(re.search(r'WIDTH=(\d+)',geometry)[1])/1440
 print(geometry,flush=True)
 run('xdotool','windowactivate','--sync',window)
 time.sleep(2)
 click(28,18);click(180,200)
 wait(lambda:'frame edge=4096' in log())
 click(28,18)
 before=set(run('xdotool','search','--onlyvisible','--name','.*').splitlines())
 click(412,264)
 def chooser():
  after=set(run('xdotool','search','--onlyvisible','--name','.*').splitlines())
  matches=[]
  for candidate in after-before:
   title=run('xdotool','getwindowname',candidate).strip()
   if re.search(r'Open File|打开|选择',title):matches.append(candidate)
  return matches
 wait(chooser,20)
 dialog=chooser()[0]
 time.sleep(1)
 print('chooser',run('xdotool','getwindowname',dialog),flush=True)
 run('xdotool','windowactivate','--sync',dialog)
 run('xdotool','key','ctrl+l');run('xdotool','type','--',str(source));time.sleep(.3);run('xdotool','key','Return')
 wait(lambda:len(json.loads(b.read_text())['photos'])==1)
 assert len(json.loads(a.read_text())['photos'])==1
 wait(lambda:'frame edge=4096' in log().split('load source epoch=2')[-1])
 click(1400,235);run('xdotool','key','ctrl+a');run('xdotool','type','0.75');run('xdotool','key','Return')
 wait(lambda:'value=0.75' in log())
 # Normal window-close must flush the 500ms debouncer.
 run('wmctrl','-ic',hex(int(window)))
 wait(lambda:app.poll() is not None)
 assert json.loads(b.read_text())['photos'][0]['params']['exposure']==.75
 assert json.loads(a.read_text())['photos'][0]['params'].get('exposure',0)==0
 print('PASS: system file picker imports into clicked B, not active A; close flush preserves B exposure',flush=True)
 (OUT/'result.json').write_text(json.dumps({'import_target':'B','A_photo_count':1,'B_photo_count':1,'B_exposure':.75,'close_flush':True},indent=2))
finally:
 if app.poll() is None:
  run('import','-window',window,OUT/'last-window.png')
  app.terminate()
  try:app.wait(timeout=10)
  except sp.TimeoutExpired:app.kill();app.wait()
 handle.close()
