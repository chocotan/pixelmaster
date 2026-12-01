"""CPU-only masked HLSmooth fixtures; no full kernel replay, GPU, training or export."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'train'))
import train_masked_hlsmooth as h
from masked_body_unet import MaskedBodyUNet,endpoint_at_degree as zxh_degree
from train_unet import file_sha,contract_sha


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def dump(path,value):path.write_text(json.dumps(value))


def fixture(tmp):
    parent=tmp/'parent';pairs=tmp/'hlsmooth';parent.mkdir(parents=True);pairs.mkdir()
    payload=dict(schema=2,preset='body_neutral_gray',size=512,params={'neutral_gray':100},source_sha256={},models={})
    signature=contract_sha(payload)
    dump(parent/'manifest.json',{'schema':2,'teachers':{'body_neutral_gray':{'contract':payload,'signature':signature}}})
    params={'degree':100,'body_hlsmooth':100,'high_ui':30,'low_ui':40}
    teacher=dict(schema=2,preset='body_hlsmooth',size=512,params=params,models={},
        kernel_contract=h.BODY_HLSMOOTH_CONTRACT,
        source_sha256={key:file_sha(ROOT/'turing_sdk'/(key+'.py')) for key in ('body_hlsmooth','runtime')},
        generator_sha256=file_sha(ROOT/'tools/gen_body_hlsmooth_pairs.py'),
        parent_body_pairs_manifest={'path':str(parent/'manifest.json'),'sha256':file_sha(parent/'manifest.json')},
        qualification='CPU fixture records engineering kernel identity only; no actual quality claim')
    child_signature=contract_sha(teacher)
    dump(pairs/'manifest.json',{'schema':2,'teachers':{'body_hlsmooth':{'contract':teacher,'signature':child_signature}}})
    parent_groups={};parent_commits={};commits={}
    for index,key in enumerate(['a','b']):
        source_sha=str(index+1)*64;raw_source=tmp/(key+'.jpg');raw_source.write_bytes(b'fixture raw source')
        source=np.full((512,512,3),100+index,np.uint8);mask=np.zeros((512,512),np.uint8);mask[150:350,150:350]=128
        target=source.copy();target[200:300,200:300]+=8
        parent_artifacts={};child_artifacts={}
        for directory,feature,artifacts in [(parent,'body_neutral_gray',parent_artifacts),(pairs,'body_hlsmooth',child_artifacts)]:
            for rel,img in [(f'{feature}/input/{key}.png',source),(f'{feature}/target/{key}.png',target),(f'masks/{key}.png',mask)]:
                path=directory/rel;path.parent.mkdir(parents=True,exist_ok=True);assert cv2.imwrite(str(path),img);artifacts[rel]=file_sha(path)
        pp=parent/f'commits/{key}.json';pp.parent.mkdir(exist_ok=True)
        parent_groups[key]='legacy-body-stem-'+key
        record=dict(schema=2,status='complete',source=str(raw_source),source_sha256=source_sha,
                    source_group_id=parent_groups[key],teacher_signatures={'body_neutral_gray':signature},artifacts=parent_artifacts)
        dump(pp,record);parent_commits[key]=file_sha(pp)
        cp=pairs/f'commits/{key}.json';cp.parent.mkdir(exist_ok=True)
        record.update(source_group_id='source-sha256--'+source_sha,
                      teacher_signatures={'body_hlsmooth':child_signature},artifacts=child_artifacts,
                      parent_commit={'path':str(pp),'sha256':file_sha(pp)},shape=[512,512,3])
        dump(cp,record);commits[key]=file_sha(cp)
    contract=dict(schema_version=1,architecture=h.PARENT_ARCHITECTURE,preset='body_neutral_gray',input_channels=4,output_channels=3,
        degree_endpoint=100,crop=512,pairs=str(parent),train=['a'],val=['b'],teacher_signature=signature,
        teacher={'manifest':str(parent/'manifest.json'),'sha256':file_sha(parent/'manifest.json')},source_groups=parent_groups,
        source_groups_sha256=contract_sha(parent_groups),commit_sha256=parent_commits)
    model=MaskedBodyUNet(base=2)
    checkpoint=dict(contract=contract,contract_sha256=contract_sha(contract),epoch=2,step=4,model=model.state_dict(),args={'base':2,'residual_scale':.1,'crop':512})
    path=tmp/'old/ckpt/best.pt';path.parent.mkdir(parents=True);torch.save(checkpoint,path)
    return path,pairs,tmp/'new',parent


def rewrite_teacher(pairs,change):
    path=pairs/'manifest.json';m=json.loads(path.read_text());entry=m['teachers']['body_hlsmooth'];change(entry['contract']);entry['signature']=contract_sha(entry['contract']);dump(path,m)
    for cp in (pairs/'commits').glob('*.json'):
        record=json.loads(cp.read_text());record['teacher_signatures']['body_hlsmooth']=entry['signature'];dump(cp,record)


def test_masked_hlsmooth_has_exact_zero_background_and_three_channels():
    net=h.MaskedHLSmoothUNet(base=2);x=torch.rand(1,4,32,48);x[:,3,:,:24]=0
    y=net(x)
    assert y.shape==(1,3,32,48) and torch.equal(y[:,:,:,:24],x[:,:3,:,:24])
    x[:,3]=0;assert torch.equal(net(x),x[:,:3])


def test_encoder_ignores_excluded_background_rgb():
    net=h.MaskedHLSmoothUNet(base=2).eval();x=torch.rand(1,4,32,32);x[:,3]=0;x[:,3,8:24,8:24]=.3
    changed=x.clone();changed[:,:3,:8]=.95;changed[:,:3,24:]=.05;changed[:,:3,:,0:8]=.9
    # Explicitly mutate every excluded pixel only, leaving positive soft RGB intact.
    changed[:,:3]=torch.where(x[:,3:4]>0,x[:,:3],1-x[:,:3])
    with torch.no_grad():a,b=net(x),net(changed)
    positive=(x[:,3:4]>0).expand_as(a)
    assert torch.equal(a[positive],b[positive])
    zero=~positive;assert torch.equal(a[zero],x[:,:3][zero]) and torch.equal(b[zero],changed[:,:3][zero])


def test_positive_soft_mask_conditions_without_extra_residual_multiply():
    net=h.MaskedHLSmoothUNet(base=2)
    with torch.no_grad():net.head.weight.zero_();net.head.bias.fill_(.4)
    for m in (.01,.25,1):
        x=torch.rand(1,4,32,32);x[:,3]=m;y=net(x)
        torch.testing.assert_close(y-x[:,:3],torch.full_like(y,.04),rtol=0,atol=1e-7)


def test_warmstart_copies_all_existing_four_channel_weights():
    old=MaskedBodyUNet(base=2);new=h.MaskedHLSmoothUNet(base=2)
    new.load_state_dict(old.state_dict(),strict=True)
    for key,value in old.state_dict().items():assert torch.equal(new.state_dict()[key],value)
    assert torch.equal(new.e1[0].weight,old.e1[0].weight)


def test_hlsmooth_degree_is_ordinary_lerp_not_body_zxh_saturation():
    src=np.full((8,8,3),.2,np.float32);end=np.full_like(src,.6);mask=np.full((8,8),.8,np.float32)
    assert np.array_equal(h.endpoint_at_degree(src,end,0),src)
    np.testing.assert_allclose(h.endpoint_at_degree(src,end,50),.4,atol=1e-7)
    np.testing.assert_allclose(zxh_degree(src,end,mask,50),.52,atol=1e-7)
    for bad in [-1,101,np.inf,np.nan,True,'bad']:
        with pytest.raises(ValueError):h.endpoint_at_degree(src,end,bad)


def test_prepare_binds_parent_commit_and_preserves_ids_despite_canonical_group_change(tmp_path):
    ck,pairs,out,parent=fixture(tmp_path);old,contract=h.prepare_source(ck,pairs,out,512)
    assert contract['train']==['a'] and contract['val']==['b']
    assert contract['architecture']==h.ARCHITECTURE and contract['preset']=='body_hlsmooth'
    assert contract['source_groups']['a'].startswith('source-sha256--')
    assert old['contract']['source_groups']['a']=='legacy-body-stem-a'
    assert contract['degree_control']==h.DEGREE_CONTROL
    assert contract['teacher']!=old['contract']['teacher']
    h.assert_sources(contract,full_artifacts=True)


@pytest.mark.parametrize('mutation,match',[
    (lambda x:x.pop('kernel_contract'),'kernel contract'),
    (lambda x:x['params'].update(degree=50),'degree100'),
    (lambda x:x['params'].update(low_ui=20),'degree100'),
    (lambda x:x.update(models={'zxh':'b'*64}),'models must be empty'),
    (lambda x:x['source_sha256'].pop('runtime'),'hashes incomplete'),
])
def test_wrong_teacher_contract_rejected_before_training(tmp_path,mutation,match):
    ck,pairs,out,parent=fixture(tmp_path);rewrite_teacher(pairs,mutation)
    with pytest.raises(ValueError,match=match):h.prepare_source(ck,pairs,out,512)


def test_parent_manifest_hash_or_path_mismatch_rejected(tmp_path):
    ck,pairs,out,parent=fixture(tmp_path)
    rewrite_teacher(pairs,lambda x:x['parent_body_pairs_manifest'].update(sha256='a'*64))
    with pytest.raises(ValueError,match='parent body manifest hash'):h.prepare_source(ck,pairs,out,512)
    ck,pairs,out,parent=fixture(tmp_path/'other')
    alternate=tmp_path/'same-content-manifest.json';alternate.write_bytes((parent/'manifest.json').read_bytes())
    rewrite_teacher(pairs,lambda x:x['parent_body_pairs_manifest'].update(path=str(alternate)))
    with pytest.raises(ValueError,match='path differs'):h.prepare_source(ck,pairs,out,512)


def test_parent_commit_tampering_and_missing_new_split_ids_rejected(tmp_path):
    ck,pairs,out,parent=fixture(tmp_path)
    cp=pairs/'commits/b.json';record=json.loads(cp.read_text());record['parent_commit']['sha256']='f'*64;dump(cp,record)
    with pytest.raises(ValueError,match='parent commit hash'):h.prepare_source(ck,pairs,out,512)
    ck,pairs,out,parent=fixture(tmp_path/'other')
    cp=pairs/'commits/b.json';record=json.loads(cp.read_text());record['status']='pending';dump(cp,record)
    with pytest.raises(ValueError,match='all and only frozen'):h.prepare_source(ck,pairs,out,512)


def test_changed_raw_source_group_and_warmstart_identity_rejected(tmp_path):
    ck,pairs,out,parent=fixture(tmp_path)
    cp=pairs/'commits/b.json';record=json.loads(cp.read_text());record['source_group_id']='legacy-body-stem-b';dump(cp,record)
    with pytest.raises(ValueError,match='canonical group'):h.prepare_source(ck,pairs,out,512)
    ck,pairs,out,parent=fixture(tmp_path/'other');old=torch.load(ck,weights_only=False)
    old['contract']['architecture']='MaskedFaceUNet-RGBMask4-RGB3-v1';old['contract_sha256']=contract_sha(old['contract']);torch.save(old,ck)
    with pytest.raises(ValueError,match='masked4 body-neutral'):h.prepare_source(ck,pairs,out,512)


def test_no_crop_scale_change_and_no_overwrite(tmp_path):
    ck,pairs,out,parent=fixture(tmp_path)
    with pytest.raises(ValueError,match='full512'):h.prepare_source(ck,pairs,out,256)
    out.mkdir();(out/'existing.txt').write_text('keep')
    with pytest.raises(ValueError,match='empty output'):h.prepare_source(ck,pairs,out,512)


def test_source_changed_after_preparation_rejected(tmp_path):
    ck,pairs,out,parent=fixture(tmp_path);_,contract=h.prepare_source(ck,pairs,out,512)
    ck.write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint changed'):h.assert_sources(contract)


def test_fullval_detects_identity_failure_and_exact_background(tmp_path):
    ck,pairs,out,parent=fixture(tmp_path);_,contract=h.prepare_source(ck,pairs,out,512)
    source=h.load_image(pairs,'b','input');target=h.load_image(pairs,'b','target')
    identity=h.evaluate_predictor(lambda inp:inp[:,:,:3].copy(),contract)
    repaired=h.evaluate_predictor(lambda inp:target.copy(),contract)
    assert identity['summary']['effect_mae']==pytest.approx(identity['summary']['identity_effect_mae'])
    assert repaired['summary']['effect_mae']==0
    assert repaired['summary']['zero_mask_max_abs']==0
    assert repaired['degree_control']==h.DEGREE_CONTROL
    with pytest.raises(ValueError,match='mask-zero output'):
        h.evaluate_predictor(lambda inp:inp[:,:,:3]+.001,contract)


def test_distinct_export_identity_rejects_old_body_checkpoint(tmp_path):
    ck,pairs,out,parent=fixture(tmp_path)
    with pytest.raises(ValueError,match='unqualified HLSmooth masked checkpoint'):
        h.export_masked(ck,tmp_path/'should-not-exist.onnx')
    assert not (tmp_path/'should-not-exist.onnx').exists()


def test_dynamic_tensor_mask_probes_without_export():
    net=h.MaskedHLSmoothUNet(base=2)
    for height,width in [(32,32),(32,48)]:
        for value in (0,.25,1):
            x=torch.rand(1,4,height,width);x[:,3]=value;out=net(x)
            assert out.shape==(1,3,height,width) and torch.isfinite(out).all()
            if value==0:assert torch.equal(out,x[:,:3])
