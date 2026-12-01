"""CPU head-ROI FLW fixtures; no production model export/training."""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'train'))
from train_masked_flw import MaskedFaceUNet,ROI_ADAPTER,ARCHITECTURE,prepare_source,endpoint_at_degree,assert_sources
from unet import LightUNet
from train_unet import contract_sha,file_sha

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_encoder_excluded_background_cannot_change_foreground():
    torch.manual_seed(13);net=MaskedFaceUNet(base=2)
    a=torch.rand(1,4,32,48);a[:,3]=0;a[:,3,8:24,10:35]=.4
    b=a.clone();b[:,:3]=torch.where(a[:,3:4]>0,a[:,:3],torch.rand_like(a[:,:3]))
    ya,yb=net(a),net(b)
    mask=a[:,3:4].expand_as(ya)>0
    assert torch.equal(ya[mask],yb[mask])
    assert torch.equal(ya[~mask],a[:,:3][~mask])
    assert torch.equal(yb[~mask],b[:,:3][~mask])


def test_rgb_to_four_init_and_softmask_not_double_multiplied():
    old=LightUNet(base=2);net=MaskedFaceUNet(base=2);net.init_rgb_weights(old.state_dict())
    assert torch.equal(net.e1[0].weight[:,:3],old.e1[0].weight)
    assert net.e1[0].weight[:,3].count_nonzero()==0
    with torch.no_grad():net.head.weight.zero_();net.head.bias.fill_(.2)
    x=torch.rand(1,4,32,32);x[:,3]=.25
    assert torch.allclose(net(x)-x[:,:3],torch.full_like(x[:,:3],.02),atol=1e-7)
    x[:,3]=0;assert torch.equal(net(x),x[:,:3])


def test_flw_degree_uses_lerp_not_zxh_double_alpha():
    src=np.full((8,8,3),.2,np.float32);end=np.full_like(src,.6);m=np.full((8,8),.8,np.float32)
    assert np.array_equal(endpoint_at_degree(src,end,m,0),src)
    assert np.allclose(endpoint_at_degree(src,end,m,50),.4)


def lineage_fixture(tmp_path):
    parent=tmp_path/'parent';child=tmp_path/'child';parent.mkdir(parents=True);child.mkdir()
    payload=dict(schema=2,preset='flw',size=512,params={'degree':100,'flw':100},
        source_sha256={k:'a'*64 for k in ('flw','eye_hxs','runtime')},models={'flw':'b'*64,'skin_face_seg':'c'*64})
    parent_manifest={'schema':2,'teachers':{'flw':{'contract':payload,'signature':contract_sha(payload)}}}
    (parent/'manifest.json').write_text(json.dumps(parent_manifest))
    ref={'path':str(parent/'manifest.json'),'sha256':file_sha(parent/'manifest.json')}
    child_payload=dict(payload,parent_manifest=ref,roi_adaptername=ROI_ADAPTER)
    child_manifest={'schema':2,'parent_manifest':ref,'roi_adaptername':ROI_ADAPTER,
        'teachers':{'flw':{'contract':child_payload,'signature':contract_sha(child_payload)}}}
    (child/'manifest.json').write_text(json.dumps(child_manifest))
    rng=np.random.default_rng(2)
    for key in ('a','b','c'):
        source=rng.integers(0,255,(512,512,3),dtype=np.uint8);target=source.copy();target[200:210,250:260]=150
        mask=np.zeros((512,512),np.uint8);mask[100:400,100:400]=255
        records=[]
        for folder,images in ((parent,(source,target,mask)),(child,tuple(cv2.resize(a[64:448,64:448],(512,512),interpolation=cv2.INTER_AREA) for a in (source,target,mask)))):
            artifacts={}
            for rel,image in zip((f'flw/input/{key}.png',f'flw/target/{key}.png',f'masks/{key}.png'),images):
                p=folder/rel;p.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(p),image);artifacts[rel]=file_sha(p)
            record=dict(schema=2,status='complete',source_group_id=key,source_sha256='d'*64,
                teacher_signatures={'flw':contract_sha(payload if folder==parent else child_payload)},artifacts=artifacts)
            cp=folder/f'commits/{key}.json';cp.parent.mkdir(exist_ok=True)
            if folder==child:record.update(parent_commit={'path':str(parent/f'commits/{key}.json'),'sha256':file_sha(parent/f'commits/{key}.json')},parent_crop_xywh=[64,64,384,384])
            cp.write_text(json.dumps(record))
    teacher={'manifest':str(parent/'manifest.json'),'sha256':file_sha(parent/'manifest.json')}
    groups={'a':'a','b':'b','c':'c'}
    contract=dict(schema_version=1,preset='flw',pairs=str(parent),crop=128,teacher=teacher,train=['a','b'],val=['c'],
        source_groups=groups,source_groups_sha256=contract_sha(groups))
    ck=dict(model=LightUNet(base=2).state_dict(),contract=contract,contract_sha256=contract_sha(contract),epoch=2,step=5,
        args=dict(base=2,residual_scale=.1,preset='flw',crop=128))
    path=tmp_path/'old/ckpt/best.pt';path.parent.mkdir(parents=True);torch.save(ck,path)
    return path,child,tmp_path/'new'


def test_approved_head_lineage_preserves_old_ids_and_records_new_architecture(tmp_path):
    cp,pairs,out=lineage_fixture(tmp_path)
    old,new=prepare_source(cp,pairs,out,256)
    assert new['train']==old['contract']['train'] and new['val']==old['contract']['val']
    assert new['architecture']==ARCHITECTURE and new['input_channels']==4
    assert new['teacher']!=old['contract']['teacher']
    assert new['parent_manifest']['sha256']==old['contract']['teacher']['sha256']
    assert_sources(new)


@pytest.mark.parametrize('mutation',['parent_hash','parent_models','group','roi','artifact'])
def test_head_lineage_rejects_unknown_teacher_group_or_spatial_transform(tmp_path,mutation):
    cp,pairs,out=lineage_fixture(tmp_path)
    path=pairs/'commits/c.json';record=json.loads(path.read_text())
    if mutation=='parent_hash':record['parent_commit']['sha256']='f'*64
    elif mutation=='group':record['source_group_id']='a'
    elif mutation=='roi':record['parent_crop_xywh']=[0,0,512,512]
    elif mutation=='artifact':
        p=pairs/'flw/target/c.png';im=cv2.imread(str(p));im[0,0]=0;cv2.imwrite(str(p),im);record['artifacts']['flw/target/c.png']=file_sha(p)
    else:
        mp=pairs/'manifest.json';m=json.loads(mp.read_text());payload=m['teachers']['flw']['contract']
        payload['models']['flw']='e'*64;m['teachers']['flw']['signature']=contract_sha(payload);mp.write_text(json.dumps(m))
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):prepare_source(cp,pairs,out,256)
