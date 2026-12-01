"""CPU fixtures for new native302allskin conditioning policy, no real inference."""
from pathlib import Path
import sys,json,importlib.util
import numpy as np,pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('native_skin_expanded',ROOT/'tools/gen_expanded_body_tone_latents_native_skin.py')
gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)


def test_condition_uses_native302_fixed608_allskin_without_face_subtraction():
 scene=np.zeros((64,96,3),np.float32);calls=[]
 p=np.linspace(0,1,64*96,dtype=np.float32).reshape(64,96)
 def runner(rt,key,image,**kwargs):
  calls.append((key,image.shape,kwargs));return p[...,None]
 result=gen.native_fullskin_condition(None,scene,runner)
 assert calls==[('skin_seg_native',(64,96,3),dict(max_side=None,fixed_size=(608,608)))]
 np.testing.assert_array_equal(result,p)
 # No threshold, filled face removal or allones replacement: fractional values preserved.
 assert np.any((result>0)&(result<1)) and result[0,0]==0 and result[-1,-1]==1


def test_zero_native_condition_stays_zero_and_never_falls_back_to_sdk32_or_ones():
 calls=[]
 def runner(rt,key,scene,**kwargs):calls.append(key);return np.zeros(scene.shape[:2]+(1,),np.float32)
 result=gen.native_fullskin_condition(None,np.ones((32,48,3),np.float32),runner)
 assert calls==['skin_seg_native'] and not np.any(result)


@pytest.mark.parametrize('bad',['shape','nan','range'])
def test_bad_native_condition_rejected(bad):
 def runner(rt,key,scene,**kwargs):
  p=np.zeros((32,48,1),np.float32)
  if bad=='shape':return p[:16]
  if bad=='nan':p[0,0]=np.nan
  if bad=='range':p[0,0]=2
  return p
 with pytest.raises(ValueError):gen.native_fullskin_condition(None,np.ones((32,48,3),np.float32),runner)


def test_sdk32_comparison_requires_identical_source_and_preserves_old_labels(tmp_path):
 root=tmp_path/'old';root.mkdir();(root/'commits').mkdir();(root/'samples').mkdir()
 source=np.full((16,16,3),128,np.uint8);oldcondition=np.zeros((16,16),np.uint8);oldtarget=source.copy()
 artifact=root/'samples/a.npz';np.savez(artifact,source_full_u8=source,condition_full_u8=oldcondition,target_u8=oldtarget)
 header=dict(kind='body-tone-native60-expanded-sourceSHA-train-old40val-refs');header['signature']=gen.digest(header)
 (root/'manifest.json').write_text(json.dumps(header))
 record=dict(status='complete',manifest_signature=header['signature'],artifact='samples/a.npz',artifact_sha256=gen.sha(artifact))
 (root/'commits/a.json').write_text(json.dumps(record));before=gen.sha(artifact)
 comparison=gen.compare_existing(root,'a',source,np.full((16,16),255,np.uint8),source+2)
 assert comparison['sdk32_condition_empty'] and comparison['native302_condition_mean']==1
 assert comparison['target_adapter_difference_mae_u8']==2 and gen.sha(artifact)==before
 with pytest.raises(ValueError,match='source differs'):gen.compare_existing(root,'a',source+1,np.ones((16,16),np.uint8),source)
