"""CPU fixtures: fake teacher only, no actual ONNX, GPU, training or download."""
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('exposed_body_pairs',ROOT/'tools/gen_exposed_body_pairs.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def savejson(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))


def input_fixture(tmp_path,aliases=False):
    source=tmp_path/'source.png';source.parent.mkdir(parents=True,exist_ok=True)
    assert cv2.imwrite(str(source),np.full((80,80,3),110,np.uint8))
    root=tmp_path/'prepared';root.mkdir()
    mask=np.zeros((512,512),np.uint8);mask[260:262,200:216]=255  #just32 pixels, acceptable small skin.
    pixels=np.full((512,512,3),110,np.uint8)
    source_sha=mod.sha(source);groups={};total=0
    for group in (['ffhq--first','crhd--alias'] if aliases else ['ffhq--first']):
        refs=[]
        for index in range(2):
            ident=group+'--component'+str(index)
            artifacts={}
            for prefix,data in [('inputs',pixels),('masks',mask)]:
                path=root/prefix/(ident+'.png');path.parent.mkdir(exist_ok=True)
                assert cv2.imwrite(str(path),data);artifacts[prefix+'/'+ident+'.png']=mod.sha(path)
            record=dict(schema=1,id=ident,status='input_and_mask_only_no_teacher_target',
                        source=str(source),source_sha256=source_sha,source_group_id=group,
                        output_face_overlap_nonzero_pixels=0,component_face_overlap_pixels=0,
                        resize=[512,512],component={'pixels':32},crop_native_xywh=[0,0,40,40],artifacts=artifacts)
            rel='records/'+ident+'.json';savejson(root/rel,record)
            refs.append(dict(id=ident,path=rel,sha256=mod.sha(root/rel)));total+=1
        value=dict(source_group_id=group,source=str(source),source_sha256=source_sha,
                   no_face_overlap=True,selected_components_disjoint=True,records=refs)
        path=root/'groups'/(group+'.json');savejson(path,value);groups[group]=mod.sha(path)
    manifest=dict(schema=1,criteria=dict(face_external_contours_filled=True,face_dilation=7,
                                       native_threshold=.8,output_size=512,full32='QA_only_not_multiplied'),
                  models={'skin_seg_native':'1'*64,'skin_face_seg':'2'*64,'skin_full_seg':'3'*64})
    summary=dict(schema=1,status='complete',errors=[],teacher_targets_created=0,groups_sha256=groups,inputs=total)
    savejson(root/'preparation_manifest.json',manifest);savejson(root/'preparation_summary.json',summary)
    return root,source


def resign_records(root,callback):
    summary=json.loads((root/'preparation_summary.json').read_text())
    for group in summary['groups_sha256']:
        path=root/'groups'/(group+'.json');data=json.loads(path.read_text())
        for ref in data['records']:
            rp=root/ref['path'];record=json.loads(rp.read_text());callback(record,rp)
            savejson(rp,record);ref['sha256']=mod.sha(rp)
        savejson(path,data);summary['groups_sha256'][group]=mod.sha(path)
    savejson(root/'preparation_summary.json',summary)


def test_original_source_sha_unifies_two_components_and_dataset_aliases(tmp_path):
    root,source=input_fixture(tmp_path,aliases=True)
    jobs,identity=mod.load_prepared_index(root)
    assert len(jobs)==4
    assert {j['source_group_id'] for j in jobs}=={'source-sha256--'+mod.sha(source)}
    assert len({j['input_group_id'] for j in jobs})==2
    assert identity['source_count']==1


def test_limit_never_changes_canonical_group_identity(tmp_path):
    root,source=input_fixture(tmp_path,aliases=True)
    jobs,_=mod.load_prepared_index(root,limit=1)
    assert len(jobs)==1 and jobs[0]['source_group_id']=='source-sha256--'+mod.sha(source)


@pytest.mark.parametrize('target',['image','mask','record','group','source'])
def test_changed_bytes_rejected_before_target_generation(tmp_path,target):
    root,source=input_fixture(tmp_path)
    jobs,_=mod.load_prepared_index(root);first=jobs[0]
    changed={'image':first['input_path'],'mask':first['mask_path'],'record':first['record_path'],
             'group':first['group_path'],'source':source}[target]
    changed.write_bytes(b'tampered')
    with pytest.raises((ValueError,json.JSONDecodeError)):
        mod.load_prepared_index(root)


def test_unsafe_input_path_rejected_even_if_links_are_resigned(tmp_path):
    root,_=input_fixture(tmp_path)
    def corrupt(record,path):record['artifacts']={'../escaped.png':'1'*64,'masks/foo.png':'2'*64}
    resign_records(root,corrupt)
    with pytest.raises(ValueError,match='artifact set'):mod.load_prepared_index(root)
    with pytest.raises(ValueError,match='unsafe'):mod.safe_artifact(root,'../escaped.png')


def test_input_face_overlap_rejected_even_if_hashes_match(tmp_path):
    root,_=input_fixture(tmp_path)
    resign_records(root,lambda r,p:r.update(output_face_overlap_nonzero_pixels=1))
    with pytest.raises(ValueError,match='face protection'):mod.load_prepared_index(root)


def test_group_mapping_tampering_rejected_after_resigning(tmp_path):
    root,_=input_fixture(tmp_path)
    resign_records(root,lambda r,p:r.update(source_group_id='unexpected'))
    with pytest.raises(ValueError,match='mapping mismatch'):mod.load_prepared_index(root)


def test_preparation_must_be_complete_input_only_with_required_mask_policy(tmp_path):
    root,_=input_fixture(tmp_path)
    path=root/'preparation_summary.json';summary=json.loads(path.read_text());summary['status']='running';savejson(path,summary)
    with pytest.raises(ValueError,match='completed input-only'):mod.load_prepared_index(root)
    summary['status']='complete';savejson(path,summary)
    mp=root/'preparation_manifest.json';m=json.loads(mp.read_text());m['criteria']['face_external_contours_filled']=False;savejson(mp,m)
    with pytest.raises(ValueError,match='mask policy'):mod.load_prepared_index(root)


def test_body_target_uses_supplied_mask_full_one_navel_zero_and_keeps_protected_pixels(tmp_path):
    root,_=input_fixture(tmp_path);jobs,_=mod.load_prepared_index(root);out=tmp_path/'pairs';out.mkdir()
    observed=[]
    def fake_teacher(rt,source,body,full,navels):
        observed.append((body.copy(),full.copy(),navels.copy()))
        #Independent literal opaque Body878 formula for a control that brightens.
        layer=np.clip(source+2*np.full_like(source,.6)-1,0,1)
        target=source+np.clip(2*body,0,1)*(layer-source)
        class Cached:
            def at(self,degree):
                assert degree==100
                return target
        return Cached()
    entry={'signature':'a'*64}
    result=mod.generate_one(jobs[0],out,entry,None,teacher=fake_teacher)
    assert result['status']=='ok' and result['changed_pixels']==32 and result['outside_mask_max_u8']==0
    body,full,navel=observed[0];assert np.all(full==1) and np.all(navel==0)
    commit=json.loads((out/'commits'/(jobs[0]['id']+'.json')).read_text())
    assert commit['source_group_id']==jobs[0]['source_group_id']
    assert commit['input_group_id']==jobs[0]['id']
    assert commit['preparation_source_group_id']==jobs[0]['input_group_id']
    assert commit['navel_protection']=='not_qualified_explicit_zero'
    assert set(commit['artifacts'])=={f'body_neutral_gray/input/{jobs[0]["id"]}.png',
                                      f'body_neutral_gray/target/{jobs[0]["id"]}.png',f'masks/{jobs[0]["id"]}.png'}
    for path,digest in commit['artifacts'].items():assert mod.sha(out/path)==digest


def test_teacher_that_changes_zero_mask_pixels_never_commits(tmp_path):
    root,_=input_fixture(tmp_path);jobs,_=mod.load_prepared_index(root);out=tmp_path/'pairs';out.mkdir()
    class Bad:
        def at(self,degree):return np.ones((512,512,3),np.float32)
    with pytest.raises(ValueError,match='protected zero-mask'):
        mod.generate_one(jobs[0],out,{'signature':'a'*64},None,teacher=lambda *a:Bad())
    assert not (out/'commits').exists()


def test_source_change_during_teacher_is_not_committed(tmp_path):
    root,source=input_fixture(tmp_path);jobs,_=mod.load_prepared_index(root);out=tmp_path/'pairs';out.mkdir()
    def teacher(rt,image,*masks):
        source.write_bytes(b'changed-during-inference')
        class Cache:
            def at(self,degree):return image.copy()
        return Cache()
    with pytest.raises(ValueError,match='source changed during'):
        mod.generate_one(jobs[0],out,{'signature':'a'*64},None,teacher=teacher)
    assert not (out/'commits').exists()
