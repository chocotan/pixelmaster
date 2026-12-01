"""CPU-only eye-pair fixtures: coordinate math, mask polarity, grouping, atomic provenance."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('eye_pair_generator',ROOT/'tools/gen_eye_hxs_pairs.py')
gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)


def test_parser_rgb512_mean_std_exact_channel_order():
    source=np.zeros((8,16,3),np.uint8);source[:]=[123,117,104]
    tensor=gen.parser_input(source)
    assert tensor.shape==(1,3,512,512) and tensor.dtype==np.float32
    expected=(np.array([123,117,104],np.float32)-gen.MEAN)/gen.STD
    np.testing.assert_allclose(tensor[0,:,300,100],expected,atol=0)


def test_softmax_white_and_iris_are_distinct_not_rgb_guess():
    logits=np.full((1,22,3,5),-1000,np.float32)
    logits[:,4]=1000
    planes=gen.parser_planes(logits)
    np.testing.assert_allclose(planes['white'],1)
    np.testing.assert_allclose(planes['iris'],0)
    assert not planes['hard_iris'].any()
    logits[:,4]=-1000;logits[:,19]=1000
    iris=gen.parser_planes(logits)
    assert iris['hard_iris'].all() and np.all(iris['iris']==1)
    assert np.all(iris['white']==0)


@pytest.mark.parametrize('bad',[np.zeros((22,4,4)),np.zeros((1,21,4,4)),np.full((1,22,4,4),np.nan)])
def test_bad_parser_outputs_rejected(bad):
    with pytest.raises(ValueError):gen.parser_planes(bad)


def test_pixel_center_native_crop_to_parser_grid_coordinates():
    # Native source8x8 -> parser4x4. Crop x2/y2/w4/h4 -> output2x2:
    # sampled parser pixel centers are exactly1/2, not an off-by-half approximation.
    white=np.tile(np.array([0,.2,.6,.9],np.float32),(4,1))
    planes={'white':white,'iris':np.zeros((4,4),np.float32),'hard_iris':np.zeros((4,4),np.uint8)}
    polygon=[[2,2],[4,2],[6,2],[6,6],[4,6],[2,6]]
    allow,hard,poly=gen.eye_allow_mask(planes,(8,8),[2,2,4,4],polygon,(2,2))
    np.testing.assert_allclose(allow[...,0],[[.2,.6],[.2,.6]],atol=0)
    assert not hard.any() and poly.all()


def test_iris_high_protection_polygon_exterior_exact_zero():
    planes={'white':np.ones((32,32),np.float32),
            'iris':np.zeros((32,32),np.float32),'hard_iris':np.zeros((32,32),np.uint8)}
    planes['iris'][12:20,12:20]=.7;planes['hard_iris'][12:20,12:20]=1
    polygon=[[4,16],[9,7],[24,7],[28,16],[24,25],[9,25]]
    allow,hard,poly=gen.eye_allow_mask(planes,(32,32),[0,0,32,32],polygon,(32,32))
    assert hard.any() and (poly==0).any()
    np.testing.assert_array_equal(allow[...,0][hard],0)
    np.testing.assert_array_equal(allow[...,0][poly==0],0)
    assert allow[16,8,0]>0
    # Generator passes 1-allow as SkinMode1 protection; full1 cannot reverse iris.
    assert np.all((1-allow[...,0])[hard]==1)


@pytest.mark.parametrize('rect',[[0,0,0,4],[-1,0,4,4],[30,0,4,4]])
def test_crop_outside_source_rejected(rect):
    p={'white':np.ones((32,32),np.float32),'iris':np.zeros((32,32),np.float32),'hard_iris':np.zeros((32,32),np.uint8)}
    with pytest.raises(ValueError):gen.eye_allow_mask(p,(32,32),rect,[[0,0]]*6)


def make_inputs(folder,groups=2):
    folder.mkdir();records=folder/'records';records.mkdir()
    for i in range(groups):
        source=folder/f'source{i}.png';gen.atomic_png(source,np.full((64,64,3),100+i,np.uint8))
        for side in ['eye36','eye42']:
            key=f'ffhq--{i:05d}--{side}';path=folder/'inputs'/(key+'.png')
            gen.atomic_png(path,np.full((256,256,3),100+i,np.uint8))
            rec={'id':key,'source_group_id':f'ffhq--{i:05d}',
                 'source':str(source),'source_sha256':gen.sha(source),'path':str(path.relative_to(folder)),
                 'sha256':gen.sha(path),'shape':[256,256,3],'native_crop_xywh':[16,16,32,32],
                 'eye_polygon68':[[18,32],[24,20],[40,20],[46,32],[40,44],[24,44]],
                 'status':'input_candidate_not_teacher_target'}
            gen.atomic_json(records/(key+'.json'),rec)
    return folder


def test_limit_does_not_split_left_right_source_group(tmp_path):
    src=make_inputs(tmp_path/'eyes',3)
    result=gen.discover(src,3)
    assert len(result)==1 and len(result[0][1])==2
    both=gen.discover(src,4)
    assert len(both)==2 and sum(len(g) for _,g in both)==4
    assert len({r['source_group_id'] for _,rs in both for r in rs})==2


class FakeParser:
    def __init__(self):self.calls=[]
    def get_inputs(self):return [SimpleNamespace(name='input')]
    def run(self,unused,feed):
        self.calls.append(feed['input'].copy())
        logits=np.full((1,22,32,32),-10,np.float32);logits[:,4]=6
        logits[:,4,13:19,13:19]=-10;logits[:,19,13:19,13:19]=10
        return [logits]


class FakeRuntime:
    def __init__(self,bad=False):self.calls=[];self.bad=bad
    def run(self,key,tensor):
        self.calls.append((key,tensor.copy()))
        return np.full_like(tensor,1.2 if self.bad else .6)


@pytest.fixture
def generation(tmp_path,monkeypatch):
    src=make_inputs(tmp_path/'inputs',1);out=tmp_path/'pairs';out.mkdir()
    parser_weight=tmp_path/'fakeparser.onnx';parser_weight.write_bytes(b'fixture weights not executed')
    hxs=tmp_path/'fakehxs.onnx';hxs.write_bytes(b'fixture hxs weights not executed')
    parser_source=tmp_path/'parser.rs';parser_source.write_text('fixture parser provenance')
    monkeypatch.setattr(gen,'get',lambda key:SimpleNamespace(path=hxs))
    monkeypatch.setattr(gen,'PARSER_SOURCE',parser_source)
    groups=gen.discover(src,100);entry=gen.make_contract(src,groups,parser_weight)
    parser=FakeParser();rt=FakeRuntime()
    g=gen.Generator(src,out,entry,parser_weight,'CPUExecutionProvider',lambda:parser,lambda:rt)
    return SimpleNamespace(src=src,out=out,groups=groups,entry=entry,parser=parser,rt=rt,g=g)


def test_group_cache_pair_commits_mask_polarity_and_exact_protection(generation):
    d=generation
    result=d.g.group(d.groups[0])
    assert len(result)==2 and len(d.parser.calls)==1 and len(d.rt.calls)==2
    for row in result:
        commit=json.loads((d.out/'commits'/(row['id']+'.json')).read_text())
        assert commit['source_group_id']=='ffhq--00000'
        assert commit['teacher_signatures']=={'eye_hxs':d.entry['signature']}
        assert commit['changed_npix']>0 and commit['iris_protected_npix']>0
        assert commit['iris_protected_max_u8']==0 and commit['polygon_outside_max_u8']==0
        for rel,expected in commit['artifacts'].items():assert gen.sha(d.out/rel)==expected
        source=gen.read_rgb(d.out/'eye_hxs/input'/(row['id']+'.png'))
        target=gen.read_rgb(d.out/'eye_hxs/target'/(row['id']+'.png'))
        mask=cv2.imread(str(d.out/'masks'/(row['id']+'.png')),cv2.IMREAD_GRAYSCALE)
        iris=cv2.imread(str(d.out/'iris_masks'/(row['id']+'.png')),cv2.IMREAD_GRAYSCALE)>0
        np.testing.assert_array_equal(target[iris],source[iris])
        assert mask[iris].max()==0
    again=d.g.group(d.groups[0])
    assert all(r['status']=='resumed' for r in again)
    assert len(d.parser.calls)==1 and len(d.rt.calls)==2


def test_bad_hxs_output_never_committed_or_clipped(generation):
    d=generation;d.rt.bad=True
    with pytest.raises(ValueError,match='control'):d.g.group(d.groups[0])
    assert list((d.out/'commits').glob('*.json'))==[]


def test_original_source_tampering_fails_before_parser(generation):
    d=generation;source=Path(d.groups[0][1][0]['source']);source.write_bytes(b'changed fixture')
    with pytest.raises(ValueError,match='source hash'):d.g.group(d.groups[0])
    assert not d.parser.calls


def test_input_record_tampering_never_commits(generation):
    d=generation;path=Path(d.groups[0][1][0]['record_path']);path.write_text('{}')
    with pytest.raises(ValueError,match='record/input'):d.g.group(d.groups[0])
    assert list((d.out/'commits').glob('*.json'))==[]


def test_contract_records_engineering_boundary_and_all_code_hashes(generation):
    c=generation.entry['contract']
    assert c['preset']=='eye_hxs' and c['size']==256 and c['params']=={'eye_hxs':100}
    assert c['adaptation']['white_classes']==[4,5] and c['adaptation']['iris_classes']==[19,20]
    assert 'not recovered original' in c['adaptation']['qualification']
    assert set(c['source_sha256'])=={'eye_hxs','runtime','generator','parser_rust'}
    assert gen.digest(c)==generation.entry['signature']
    assert len(c['inputs_index'])==2 and c['inputs_index'][0]['source_group_id']==c['inputs_index'][1]['source_group_id']
