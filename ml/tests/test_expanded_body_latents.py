"""CPU fixtures: expanded one-pass native labels, sourceSHA holdout exclusion, no real nets."""
from pathlib import Path
import sys,json,importlib.util
import cv2,numpy as np,pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('expanded_latents',ROOT/'tools/gen_expanded_body_tone_latents.py')
gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)
from gen_body_tone_latents import reconstruct_luts


def weights():
 c2,c1,c0=np.meshgrid(*(np.linspace(0,1,17,dtype=np.float32),)*3,indexing='ij')
 identity=np.stack([c0.reshape(-1),c1.reshape(-1),c2.reshape(-1)]).reshape(1,1,1,14739)
 basis=np.zeros((1,5,12,14739),np.float32);basis[:,0]=.05
 return basis,identity


class FakeSession:
 def __init__(self,basis,identity):self.basis=basis;self.identity=identity;self.calls=[]
 def run(self,names,feeds):
  tensor=feeds['input'];self.calls.append(tensor.copy())
  coeff=np.zeros((1,60,1,1),np.float32);coeff.reshape(1,5,12)[:,0,:]=1 if len(self.calls)==1 else .5
  att=np.zeros((1,12,*tensor.shape[-2:]),np.float32);att[:,0]=1
  return [reconstruct_luts(coeff,self.basis,self.identity),att,coeff]


def test_measured_zero_condition_is_preserved_and_exactly_two_forward_calls():
 basis,identity=weights();session=FakeSession(basis,identity)
 source=np.full((512,512,3),128,np.uint8);condition=np.zeros((512,512),np.uint8)
 edit=np.full((512,512),255,np.uint8);edit[:128]=0
 arrays,checks=gen.one_pass_labels(session,source,condition,edit,basis,identity)
 assert len(session.calls)==2 and checks['teacher_predictor_forwards']==2
 assert checks['conditioning_empty'] and checks['conditioning_full_empty']
 assert np.count_nonzero(session.calls[0][:,3])==0 and np.count_nonzero(session.calls[1][:,3])==0
 assert np.any(session.calls[0][:,:3]!=session.calls[1][:,:3])
 assert arrays['target_u8'].shape==source.shape and arrays['target_u8'].dtype==np.uint8
 np.testing.assert_array_equal(arrays['target_u8'][:128],source[:128])
 assert np.any(arrays['target_u8'][128:]!=source[128:])
 assert checks['target_background_exact'] and checks['endpoint_reconstruction_max_u8']==0
 assert arrays['attentions_stage1'].dtype==np.float32


def test_target_clips_and_known_edit_alpha_applies_once():
 basis,identity=weights();session=FakeSession(basis,identity)
 source=np.full((512,512,3),250,np.uint8);condition=np.zeros((512,512),np.uint8);edit=np.full((512,512),21,np.uint8)
 arrays,checks=gen.one_pass_labels(session,source,condition,edit,basis,identity)
 # rawD saturates255, alpha=63/255: source250 + alpha*5 rounds251.
 assert arrays['raw_result_u8'].max()==255
 assert arrays['target_u8'].min()==251 and arrays['target_u8'].max()==251
 assert arrays['source_full_u8'].shape==(512,512,3) and arrays['edit_full_u8'][0,0]==21


def test_condition_remap_matches_prepared_native_pixel_centers():
 p=np.arange(16,dtype=np.float32).reshape(4,4)/15
 out=gen.crop_condition(p,[8,8,3],[2,2,4,4],size=2)
 np.testing.assert_array_equal(out,np.rint(p[1:3,1:3]*255).astype(np.uint8))
 with pytest.raises(ValueError):gen.crop_condition(p,[8,8,3],[7,7,4,4],size=2)


def prep_fixture(root):
 root.mkdir();sources=[];group_hash={};count=0
 # Two aliases have byte-identical originals, so BOTH must be excluded by sourceSHA.
 for alias,payload in [('aliasA',b'heldout original'),('aliasB',b'heldout original'),('eligibleC',b'new training original')]:
  original=root/(alias+'.jpg');original.write_bytes(payload);signature=gen.sha(original)
  sources.append(dict(source_group_id=alias,path=str(original),sha256=signature))
  recs=[]
  for k in range(2):
   key=alias+'--component'+str(k);artifacts={}
   for rel,shape in [(f'inputs/{key}.png',(512,512,3)),(f'masks/{key}.png',(512,512))]:
    p=root/rel;p.parent.mkdir(exist_ok=True);assert cv2.imwrite(str(p),np.full(shape,128,np.uint8));artifacts[rel]=gen.sha(p)
   record=dict(id=key,source=str(original),source_sha256=signature,source_group_id=alias,
               status='input_and_mask_only_no_teacher_target',output_face_overlap_nonzero_pixels=0,
               mask='native302 * outside_contour_filled_dilated7_face24; full32_QA_only',crop_native_xywh=[0,0,512,512],source_shape=[512,512,3],artifacts=artifacts)
   rp=root/'records'/(key+'.json');rp.parent.mkdir(exist_ok=True);rp.write_text(json.dumps(record));recs.append(dict(id=key,path=str(rp.relative_to(root)),sha256=gen.sha(rp)));count+=1
  group=dict(source=str(original),source_sha256=signature,source_group_id=alias,records=recs)
  gp=root/'groups'/(alias+'.json');gp.parent.mkdir(exist_ok=True);gp.write_text(json.dumps(group));group_hash[alias]=gen.sha(gp)
 manifest=dict(criteria=dict(face_external_contours_filled=True,full32='QA_only_not_multiplied'),sources=sources,models={'skin_full_seg':'f'*64})
 summary=dict(status='complete',errors=[],all_face_excluded=True,groups_sha256=group_hash,inputs=count,source_groups_with_inputs=3)
 (root/'preparation_manifest.json').write_text(json.dumps(manifest));(root/'preparation_summary.json').write_text(json.dumps(summary))
 return gen.sha(root/'aliasA.jpg')


def test_every_alias_and_component_of_holdout_SHA_excluded_not_group_names(tmp_path):
 root=tmp_path/'inputs';heldout=prep_fixture(root)
 selected,excluded,stats=gen.inspect_prepared(root,{heldout},limit=1)
 assert len(selected)==2 and len(excluded)==4
 assert {r['original_alias'] for r in excluded}=={'aliasA','aliasB'}
 assert {r['original_alias'] for r in selected}=={'eligibleC'}
 assert {r['group'] for r in selected}.isdisjoint({heldout})
 assert len({r['group'] for r in selected})==1 and stats['selected_canonical_groups']==1


def test_preparation_record_changed_is_not_silently_accepted(tmp_path):
 root=tmp_path/'inputs';heldout=prep_fixture(root)
 (root/'records/eligibleC--component0.json').write_text('{}')
 with pytest.raises(ValueError,match='component record changed'):gen.inspect_prepared(root,{heldout},0)


def validation_fixture(root):
 root.mkdir();pairs=root/'source_pairs';pairs.mkdir();(pairs/'manifest.json').write_text('{"source":"fixture"}')
 split=dict(train=['oldtrain'],val=['oldval'],source_groups={'oldtrain':'oldGroupA','oldval':'oldGroupB'})
 sp=root/'split.json';sp.write_text(json.dumps(split));selection=[dict(id='oldval',partition='val',source_sha256='a'*64)]
 h=dict(kind='body-tone-native60-latents-two-stage',source_model_sha256=gen.MODEL_SHA256,source_split=str(sp),source_split_sha256=gen.sha(sp),
        source_pairs=str(pairs),source_teacher_manifest_sha256=gen.sha(pairs/'manifest.json'),selection=selection)
 h['signature']=gen.digest(h);(root/'manifest.json').write_text(json.dumps(h))
 artifacts={}
 for name in ['input','target','conditioning','mask']:
  p=pairs/(name+'.png');assert cv2.imwrite(str(p),np.full((16,16,3),128,np.uint8));artifacts[name+'.png']=gen.sha(p)
 cp=pairs/'commits/oldval.json';cp.parent.mkdir();cp.write_text('{"fixture":"original sourcecommit"}')
 sample=root/'samples/oldval.npz';sample.parent.mkdir();np.savez(sample,fixture=np.arange(3))
 record=dict(status='complete',partition='val',manifest_signature=h['signature'],source_sha256='a'*64,group='oldGroupB',
             artifact='samples/oldval.npz',artifact_sha256=gen.sha(sample),source_commit_sha256=gen.sha(cp),source_artifacts=artifacts)
 commit=root/'commits/oldval.json';commit.parent.mkdir();commit.write_text(json.dumps(record))
 return root


def test_old_validation_is_hash_pinned_by_reference_and_never_copied(tmp_path):
 root=validation_fixture(tmp_path/'old');before={str(p):gen.sha(p) for p in root.rglob('*') if p.is_file()}
 refs,identity=gen.validation_references(root,expected_count=1)
 assert len(refs)==1 and refs[0]['partition']=='val' and refs[0]['group']=='a'*64
 assert refs[0]['artifact_path']==str(root.resolve()/'samples/oldval.npz')
 assert identity['excluded_source_sha256']==['a'*64]
 assert before=={str(p):gen.sha(p) for p in root.rglob('*') if p.is_file()}
 (root/'samples/oldval.npz').write_bytes(b'changed')
 with pytest.raises(ValueError,match='NPZ changed'):gen.validation_references(root,expected_count=1)
