"""CPU-only fake artifact and metric contracts, no trained model or real inference."""
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('feature_evaluation',ROOT/'train/evaluate_feature.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def fixture(tmp_path,role='body_neutral_gray'):
    pairs=tmp_path/'pairs';pairs.mkdir()
    policy=ev.FEATURE_POLICIES[role]
    payload=dict(schema=2,preset=role,size=policy['size'],params={n:100 for n in policy['degree_fields']},
        source_sha256={n:'a'*64 for n in policy['sources']},models={n:'b'*64 for n in policy['models']})
    if role == 'body_skin_unify':
        payload['params']['twice_alpha']=1
        payload.update(channel_order='RGBengineering',
            mask_adaptation='SKIN_FULL SDK32 scene-resize/crop; body/full intersector stored mask',
            mathematics='two native LUT stages; explicit engineering adaptation',
            source_pairs_manifest_sha256='c'*64,generator_sha256='d'*64)
    signature=ev.canonical_sha(payload)
    manifest=dict(schema=2,teachers={role:dict(contract=payload,signature=signature)})
    (pairs/'manifest.json').write_text(json.dumps(manifest))
    size=policy['size']
    for key in ('train','val'):
        artifacts={}
        for rel in (f'{role}/input/{key}.png',f'{role}/target/{key}.png',f'masks/{key}.png'):
            p=pairs/rel;p.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(p),np.full((size,size,3),128,np.uint8));artifacts[rel]=ev.file_sha(p)
        if role=='eye_hxs':
            p=pairs/f'iris_masks/{key}.png';p.parent.mkdir(exist_ok=True);cv2.imwrite(str(p),np.ones((size,size),np.uint8))
            artifacts[f'iris_masks/{key}.png']=ev.file_sha(p)
        path=pairs/f'commits/{key}.json';path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(schema=2,status='complete',shape=[size,size,3],source_group_id=key,
            source_sha256='c'*64,teacher_signatures={role:signature},artifacts=artifacts)))
    identity=dict(manifest=str(pairs/'manifest.json'),sha256=ev.file_sha(pairs/'manifest.json'))
    groups={'train':'train','val':'val'}
    contract=dict(schema_version=1,preset=role,pairs=str(pairs),train=['train'],val=['val'],teacher=identity,
        source_groups=groups,source_groups_sha256=ev.canonical_sha(groups))
    model=tmp_path/'fake.onnx';model.write_bytes(b'fake-model-not-executed')
    cp=tmp_path/'fake.pt';cp.write_bytes(b'fake-checkpoint-not-loaded')
    report=dict(schema_version=1,status='passed',onnx_sha256=ev.file_sha(model),onnx_bytes=model.stat().st_size,
        checkpoint=str(cp),checkpoint_sha256=ev.file_sha(cp),preset=role,teacher=identity,teacher_signature=signature,
        split_contract=contract,contract_sha256=ev.canonical_sha(contract),
        numerical_validation={'max_abs_tolerance':1e-4,'probes':[{'max_abs':1e-6}]})
    rp=model.with_suffix('.onnx.export.json');rp.write_text(json.dumps(report))
    return model,pairs,rp


@pytest.mark.parametrize('role',ev.ROLES)
def test_all_explicit_roles_verify_and_use_native_size(tmp_path,role):
    model,pairs,rp=fixture(tmp_path,role)
    report,teacher,records,identity=ev.verify_provenance(model,pairs)
    assert list(records)==['val']
    assert teacher['contract']['size']==(256 if role=='eye_hxs' else 512)
    assert identity['model']==str(model.resolve())


@pytest.mark.parametrize('what',['model','artifact','teacher','group_leak','group_commit','fidelity'])
def test_reject_hash_group_leakage_and_numerical_contract(tmp_path,what):
    model,pairs,rp=fixture(tmp_path,'eye_hxs');report=json.loads(rp.read_text())
    if what=='model':model.write_bytes(b'changed')
    elif what=='artifact':(pairs/'iris_masks/val.png').write_bytes(b'broken')
    elif what=='teacher':(pairs/'manifest.json').write_text('{}')
    elif what=='group_leak':
        groups=report['split_contract']['source_groups'];groups['val']='train'
        report['split_contract']['source_groups_sha256']=ev.canonical_sha(groups)
        report['contract_sha256']=ev.canonical_sha(report['split_contract']);rp.write_text(json.dumps(report))
    elif what=='group_commit':
        p=pairs/'commits/val.json';r=json.loads(p.read_text());r['source_group_id']='different';p.write_text(json.dumps(r))
    else:
        report['numerical_validation']['probes'][0]['max_abs']=.01;rp.write_text(json.dumps(report))
    with pytest.raises(ValueError):ev.verify_provenance(model,pairs)


def test_model_only_infer_pads16_crops_clips_fake():
    class Session:
        def get_inputs(self):return [type('Input',(),{'name':'input'})()]
        def run(self,_,feed):
            assert feed['input'].shape==(1,3,32,32)
            return [feed['input']+2]
    out=ev.infer(Session(),np.full((17,25,3),.2,np.float32))
    assert out.shape==(17,25,3) and out.min()==out.max()==1


def test_body_saturating_mask_ratio_and_degree_zero():
    src=np.full((12,12,3),.2,np.float32);endpoint=np.full_like(src,.6)
    mask=np.full((12,12),.8,np.float32)
    assert np.array_equal(ev.degree_endpoint(src,endpoint,0,'body_neutral_gray',mask),src)
    assert np.allclose(ev.degree_endpoint(src,endpoint,50,'body_neutral_gray',mask),.52)
    assert np.allclose(ev.degree_endpoint(src,endpoint,50,'face_skin_unify',mask),.4)


def test_effect_none_identity_and_protection_diagnostics():
    src=np.full((16,16,3),.2,np.float32);target=src.copy();target[7,7]=.5
    allow=np.zeros((16,16),np.float32)
    identity=ev.image_metrics(src,target,src,allow)
    repaired=ev.image_metrics(src,target,target,allow)
    assert repaired['effect_mae']==0 and identity['effect_mae']>0
    assert ev.summarize([repaired])['identity_effect_mae']>0
    empty=ev.image_metrics(src,src,src,allow)
    assert ev.summarize([empty])['effect_mae'] is None
    stats=ev.protected_stats(src,target,target,allow,np.ones((16,16),np.float32))
    assert stats['dataset_allow_zero']['student_nonzero_pixels']==1
    assert stats['dataset_iris']['student_changed_pixels']==1



def test_native_body_tone_has_single_outer_degree_no_zxh_ratio():
    src=np.full((12,12,3),.2,np.float32);end=np.full_like(src,.6);mask=np.full((12,12),.8,np.float32)
    assert np.array_equal(ev.degree_endpoint(src,end,0,'body_skin_unify',mask),src)
    assert np.allclose(ev.degree_endpoint(src,end,50,'body_skin_unify',mask),.4)
    assert np.allclose(ev.degree_endpoint(src,end,50,'body_neutral_gray',mask),.52)


def test_native_body_tone_evaluator_rejects_double_alpha_even_with_rehashed_manifest(tmp_path):
    model,pairs,rp=fixture(tmp_path,'body_skin_unify')
    report=json.loads(rp.read_text());manifest_path=pairs/'manifest.json'
    manifest=json.loads(manifest_path.read_text());entry=manifest['teachers']['body_skin_unify']
    entry['contract']['params']['twice_alpha']=2;entry['signature']=ev.canonical_sha(entry['contract'])
    manifest_path.write_text(json.dumps(manifest));identity={'manifest':str(manifest_path),'sha256':ev.file_sha(manifest_path)}
    report['teacher']=identity;report['split_contract']['teacher']=identity
    report['teacher_signature']=entry['signature'];report['contract_sha256']=ev.canonical_sha(report['split_contract'])
    rp.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='twice_alpha'):ev.verify_provenance(model,pairs)
