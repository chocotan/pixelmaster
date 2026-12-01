"""Small CPU fixtures for four-input body model; no production training/export."""
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT/'train'))
from masked_body_unet import MaskedBodyUNet
from unet import LightUNet
from train_masked_body import prepare_source,assert_sources,evaluate_predictor,ARCHITECTURE
from train_unet import file_sha,contract_sha

@pytest.fixture(autouse=True)
def threads():
    n=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_zero_mask_exact_rgb_and_three_output_channels():
    net=MaskedBodyUNet(base=2);x=torch.rand(2,4,32,48);x[:,3]=0
    y=net(x)
    assert y.shape==(2,3,32,48) and torch.equal(y,x[:,:3])


def test_soft_mask_is_not_reapplied_to_residual():
    net=MaskedBodyUNet(base=2)
    with torch.no_grad():net.head.weight.zero_();net.head.bias.fill_(.4)
    x=torch.rand(1,4,32,32);x[:,3]=.25
    y=net(x)
    assert torch.allclose(y-x[:,:3],torch.full_like(y,.04),atol=1e-7)
    x[:,3]=0;assert torch.equal(net(x),x[:,:3])


def test_warmstart_copies_rgb_and_zeroes_new_mask_column():
    old=LightUNet(base=2);new=MaskedBodyUNet(base=2);new.init_rgb_weights(old.state_dict())
    assert torch.equal(new.e1[0].weight[:,:3],old.e1[0].weight)
    assert new.e1[0].weight[:,3].count_nonzero()==0
    for name,value in old.state_dict().items():
        if name!='e1.0.weight':assert torch.equal(new.state_dict()[name],value)
    x=torch.rand(1,3,32,32)
    assert torch.allclose(new(torch.cat([x,torch.ones_like(x[:,:1])],1)),old(x))


def test_fourth_channel_can_condition_foreground_and_receive_gradients():
    net=MaskedBodyUNet(base=2)
    x=torch.rand(1,4,32,32,requires_grad=True)
    mask=torch.full_like(x[:,3:4],.3)
    input=torch.cat([x[:,:3],mask],1)
    net(input).sum().backward()
    assert net.e1[0].weight.grad[:,3].abs().sum()>0
    y1=net(input).detach();y2=net(torch.cat([x[:,:3],mask+0.5],1)).detach()
    assert not torch.equal(y1,y2)


def test_mixed_mask_exact_zero_and_dynamic_size():
    net=MaskedBodyUNet(base=2);x=torch.rand(1,4,48,64);x[:,3,:,:32]=0
    y=net(x);assert y.shape==(1,3,48,64)
    assert torch.equal(y[:,:,:,:32],x[:,:3,:,:32])


def source_fixture(tmp_path):
    pairs=tmp_path/'pairs';pairs.mkdir(parents=True)
    payload=dict(schema=2,preset='body_neutral_gray',size=512,params={'neutral_gray':100},
        source_sha256={k:'a'*64 for k in ('body_neutral','blend','runtime')},
        models={k:'b'*64 for k in ('zxh','skin_body_seg','skin_full_seg')})
    sig=contract_sha(payload)
    (pairs/'manifest.json').write_text(json.dumps(dict(schema=2,teachers={'body_neutral_gray':{'contract':payload,'signature':sig}})))
    for key in ('a','b'):
        artifacts={}
        for rel in (f'body_neutral_gray/input/{key}.png',f'body_neutral_gray/target/{key}.png',f'masks/{key}.png'):
            p=pairs/rel;p.parent.mkdir(parents=True,exist_ok=True)
            image=np.full((512,512),255,np.uint8) if rel.startswith('masks') else np.full((512,512,3),128,np.uint8)
            cv2.imwrite(str(p),image);artifacts[rel]=file_sha(p)
        path=pairs/f'commits/{key}.json';path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(schema=2,status='complete',source_group_id=key,source_sha256='c'*64,
            teacher_signatures={'body_neutral_gray':sig},artifacts=artifacts)))
    teacher={'manifest':str(pairs/'manifest.json'),'sha256':file_sha(pairs/'manifest.json')}
    contract=dict(schema_version=1,preset='body_neutral_gray',crop=384,pairs=str(pairs),teacher=teacher,train=['a'],val=['b'])
    model=LightUNet(base=2)
    ck=dict(contract=contract,contract_sha256=contract_sha(contract),epoch=2,step=5,model=model.state_dict(),
        args=dict(base=2,residual_scale=.1,preset='body_neutral_gray',crop=384))
    cp=tmp_path/'old/ckpt/best.pt';cp.parent.mkdir(parents=True);torch.save(ck,cp)
    return cp,pairs,tmp_path/'new'


def test_new_masked_contract_preserves_ids_teacher_and_distinct_architecture(tmp_path):
    cp,pairs,out=source_fixture(tmp_path)
    old,contract=prepare_source(cp,pairs,out,512)
    assert contract['train']==['a'] and contract['val']==['b']
    assert contract['teacher']==old['contract']['teacher']
    assert contract['architecture']==ARCHITECTURE and contract['input_channels']==4
    assert contract['crop']==512 and old['contract']['crop']==384
    assert_sources(contract)


def test_source_hash_and_group_leakage_rejected(tmp_path):
    cp,pairs,out=source_fixture(tmp_path)
    _,contract=prepare_source(cp,pairs,out,512)
    cp.write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint changed'):assert_sources(contract)
    # independently valid artifact hashes but invalid group partition
    cp,pairs,out=source_fixture(tmp_path/'other')
    p=pairs/'commits/b.json';record=json.loads(p.read_text());record['source_group_id']='a';p.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='group leakage'):prepare_source(cp,pairs,out,512)


def test_source_incomplete_artifact_and_nonempty_output_rejected(tmp_path):
    cp,pairs,out=source_fixture(tmp_path)
    (pairs/'masks/b.png').write_bytes(b'bad')
    with pytest.raises(ValueError,match='hash mismatch'):prepare_source(cp,pairs,out,512)
    cp,pairs,out=source_fixture(tmp_path/'other')
    out.mkdir();(out/'old.txt').write_text('old')
    with pytest.raises(ValueError,match='empty output'):prepare_source(cp,pairs,out,512)


def test_full_evaluation_enforces_exact_mask_zero(tmp_path):
    cp,pairs,out=source_fixture(tmp_path)
    # Mask files changed first require updating commits to maintain source qualification.
    for key in ('a','b'):
        p=pairs/f'masks/{key}.png';cv2.imwrite(str(p),np.zeros((512,512),np.uint8))
        c=pairs/f'commits/{key}.json';r=json.loads(c.read_text());r['artifacts'][f'masks/{key}.png']=file_sha(p);c.write_text(json.dumps(r))
    _,contract=prepare_source(cp,pairs,out,512)
    result=evaluate_predictor(lambda x:x[:,:,:3].copy(),contract)
    assert result['summary']['zero_mask_max_abs']==0 and result['summary']['background_mae']==0
    with pytest.raises(ValueError,match='not exactly preserved'):
        evaluate_predictor(lambda x:x[:,:,:3]+.001,contract)


def test_onnx_harness_fake_contract_masks_zero_soft_one(monkeypatch):
    # Tensor numerical contract mirrors export probes; no actual ONNX is produced.
    net=MaskedBodyUNet(base=2)
    for h,w in ((32,32),(32,48)):
        for value in (0,.25,1):
            x=torch.rand(1,4,h,w);x[:,3]=value;y=net(x)
            assert y.shape==(1,3,h,w) and torch.isfinite(y).all()
            if value==0:assert torch.equal(y,x[:,:3])



def test_cached_body_degree_uses_same_mask_saturation_ratio():
    from masked_body_unet import endpoint_at_degree
    src=np.full((8,8,3),.2,np.float32);end=np.full_like(src,.6);m=np.full((8,8),.8,np.float32)
    assert np.array_equal(endpoint_at_degree(src,end,m,0),src)
    assert np.array_equal(endpoint_at_degree(src,end,m,100),end)
    assert np.allclose(endpoint_at_degree(src,end,m,50),.52)
    with pytest.raises(ValueError):endpoint_at_degree(src,end,m,float('nan'))
