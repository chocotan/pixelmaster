"""Small CPU fixtures only. No model sessions/GPU/downloads/retouch targets."""
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('exposed_inputs',ROOT/'tools/prepare_exposed_skin_inputs.py')
mod = importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def coverage_fixture(tmp_path):
    root=tmp_path/'sources';root.mkdir()
    path=root/'portrait.png'
    assert cv2.imwrite(str(path),np.full((80,80,3),90,np.uint8))
    row=dict(path=str(path),relative_path='portrait.png',source_sha256=mod.sha(path),
             source_shape=[80,80,3],candidate=False)
    return dict(source=str(root),images=[row]),row


def test_filled_face_protects_eye_brow_nostril_mouth_holes():
    face=np.zeros((100,100),np.float32);face[20:70,20:70]=.9
    for y,x in [(30,30),(30,55),(45,42),(60,43)]:face[y:y+4,x:x+6]=0
    excluded=mod.whole_face_exclusion(face)
    for y,x in [(30,30),(30,55),(45,42),(60,43)]:assert excluded[y:y+4,x:x+6].all()
    assert excluded[17:73,17:73].all()
    assert not excluded[:10].any()


def test_external_contours_do_not_turn_all_face_boxes_into_rectangles():
    face=np.zeros((100,100),np.float32)
    cv2.circle(face,(25,25),10,.8,-1);cv2.circle(face,(75,75),10,.8,-1)
    excluded=mod.whole_face_exclusion(face)
    assert excluded[25,25] and excluded[75,75]
    assert not excluded[50,50]  # neck/hand between faces survives, unlike global bbox.


def test_small_hand32pixels_is_candidate_without_percent_gate():
    native=np.zeros((512,512),np.float32);native[400:402,320:336]=.99
    selected,labels=mod.exposed_components(native,np.zeros_like(native,bool))
    assert len(selected)==1 and selected[0]['pixels']==32
    assert np.count_nonzero(labels==selected[0]['label'])==32


def test_min_long_side_and_area_remove_tiny_speckles_only():
    native=np.zeros((64,64),np.float32);native[5:10,5:13]=.99  #40px, too short
    native[30:32,30:45]=.99  #30px, too few
    selected,_=mod.exposed_components(native,np.zeros_like(native,bool))
    assert selected==[]


def test_at_most_two_largest_disjoint_components():
    native=np.zeros((100,100),np.float32)
    native[5:8,5:25]=.99;native[40:44,40:60]=.99;native[80:83,70:85]=.99
    selected,labels=mod.exposed_components(native,np.zeros_like(native,bool))
    assert [x['pixels'] for x in selected]==[80,60]
    assert not np.any((labels==selected[0]['label'])&(labels==selected[1]['label']))


def test_native_crop_alignment_preserves_rgb_context_and_face_zero():
    rgb=np.zeros((80,120,3),np.uint8)
    rgb[...,0]=np.arange(120,dtype=np.uint8)[None,:]
    rgb[...,1]=np.arange(80,dtype=np.uint8)[:,None]
    rgb[...,2]=77
    native=np.tile(np.linspace(0,1,120,dtype=np.float32),(80,1))
    face=np.zeros((80,120),bool);face[20:30,30:40]=True
    crop=[20,10,40,40]
    pixels,mask,excluded=mod.crop_aligned(rgb,native,face,crop,size=40)
    np.testing.assert_array_equal(pixels,rgb[10:50,20:60])
    assert pixels[...,2].min()==77  # outside skin retains original context, never blacked.
    assert excluded[10:20,10:20].all() and not mask[excluded].any()
    np.testing.assert_allclose(mask[0],native[10,20:60],atol=1e-6)


def test_geometry_keeps_small_edge_component_with_scaleup():
    component={'bbox_audit_xywh':[0,490,14,20]}
    crop=mod.crop_geometry(component,(512,512),(1024,1024))
    x,y,w,h=crop
    assert x==0 and y+w<=1024 and w==h==60


def test_candidate_flag_is_ignored_and_dataset_prefix_prevents_alias(tmp_path):
    coverage,_=coverage_fixture(tmp_path)
    a=mod.verified_sources(coverage,'ffhq')[0]
    b=mod.verified_sources(coverage,'crhd')[0]
    assert a['group']!=b['group'] and a['group'].startswith('ffhq--')


@pytest.mark.parametrize('kind',['traversal','absolute','wrong_path','hash','duplicate'])
def test_path_and_source_tampering_rejected(tmp_path,kind):
    coverage,row=coverage_fixture(tmp_path)
    if kind=='traversal':row['relative_path']='../sources/portrait.png'
    elif kind=='absolute':row['relative_path']=row['path']
    elif kind=='wrong_path':row['path']=str(tmp_path/'other.png')
    elif kind=='hash':row['source_sha256']='0'*64
    else:coverage['images'].append(row.copy())
    with pytest.raises((ValueError,FileNotFoundError)):mod.verified_sources(coverage,'ffhq')


def test_two_components_share_group_and_persist_hashes_no_teacher(tmp_path):
    coverage,_=coverage_fixture(tmp_path);item=mod.verified_sources(coverage,'ffhq')[0]
    out=tmp_path/'out';out.mkdir()
    skin=np.zeros((512,512),np.float32);skin[100:110,20:50]=1;skin[400:405,440:460]=1
    face=np.zeros_like(skin);face[200:300,200:300]=1
    # full32 intentionally zero: it cannot veto the hands.
    def runner(key,fixed=None):
        return {'skin_seg_native':skin,'skin_face_seg':face,'skin_full_seg':np.zeros_like(skin)}[key]
    group=mod.prepare_source(item,out,'CPUExecutionProvider',runner)
    assert len(group['records'])==2 and group['selected_components_disjoint']
    assert group['no_face_overlap'] and len(group['contextual_crop_overlap'])==1
    for rec in group['records']:
        assert mod.sha(out/rec['path'])==rec['sha256']
        data=json.loads((out/rec['path']).read_text())
        assert data['source_group_id']==group['source_group_id']
        assert data['qa_full32_component_mean']==0
        assert data['output_face_overlap_nonzero_pixels']==0
        assert data['scaleup']
        for rel,digest in data['artifacts'].items():
            assert mod.sha(out/rel)==digest
            assert rel.startswith(('inputs/','masks/'))
    assert not (out/'target').exists() and not (out/'targets').exists()


def test_limit_verifies_only_selected_sources(tmp_path):
    coverage,_=coverage_fixture(tmp_path)
    coverage['images'].append(dict(relative_path='z-missing.png',path='/missing',source_sha256='0'*64))
    assert len(mod.verified_sources(coverage,'ffhq',limit=1))==1


def test_bad_probability_and_crop_rejected():
    with pytest.raises(ValueError):mod.whole_face_exclusion(np.full((3,3),np.nan))
    rgb=np.zeros((40,40,3),np.uint8);mask=np.ones((40,40),np.float32)
    with pytest.raises(ValueError):mod.crop_aligned(rgb,mask,np.zeros_like(mask,bool),[-1,0,20,20])
