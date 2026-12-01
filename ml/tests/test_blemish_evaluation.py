"""Tiny CPU fixtures only; no model loading, export, download or training."""
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('blemish_evaluator',ROOT/'train/evaluate_blemish.py')
evalmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(evalmod)

@pytest.fixture(autouse=True)
def threads():
    before=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_effect_metrics_reject_identity_as_success():
    source=np.full((16,16,3),.5,np.float32);teacher=source.copy();teacher[5:8,5:8]=.8
    mask=np.zeros((16,16),np.float32)
    identity=evalmod.image_metrics(source,teacher,source,mask)
    correct=evalmod.image_metrics(source,teacher,teacher,mask)
    assert identity['effect_pixels']==9
    assert identity['effect_mae']==pytest.approx(.3)
    assert correct['effect_mae']==0
    assert correct['identity_effect_mae']==identity['effect_mae']
    summary=evalmod.summarize([correct])
    assert summary['effect_mae']<summary['identity_effect_mae']
    assert summary['psnr']>summary['identity_psnr']
    assert summary['teacher_effect_coverage']==9/256


def test_no_effect_is_none_and_does_not_dilute_effect_pool():
    source=np.full((16,16,3),.5,np.float32);mask=np.ones((16,16),np.float32)
    empty=evalmod.image_metrics(source,source,source,mask)
    assert empty['effect_mae'] is None
    assert evalmod.summarize([empty])['effect_mae'] is None
    teacher=source.copy();teacher[0,0,0]=.8
    changed=evalmod.image_metrics(source,teacher,source,mask)
    assert evalmod.summarize([empty,changed])['effect_mae']==pytest.approx(changed['effect_mae'], abs=1e-8)
    student=source.copy();student[4,4]+=.2
    bg=evalmod.image_metrics(source,source,student,np.zeros((16,16),np.float32))
    assert bg['background_changed_pixels']==1
    assert evalmod.summarize([bg])['background_mae']>0


def test_degree_mixing_exact_identity_monotonic_no_transfer_curve():
    src=np.full((16,16,3),.3,np.float32);endpoint=np.full_like(src,.7)
    assert np.array_equal(evalmod.blend_degree(src,endpoint,0),src)
    for degree in (25,50,75,100):
        assert np.allclose(evalmod.blend_degree(src,endpoint,degree),.3+.4*degree/100)


def test_contact_selection_includes_largest_changes_and_ordered_others():
    rows=[dict(id=str(i),effect_pixels=i) for i in range(20)]
    selected=evalmod.select_examples(rows)
    assert selected[:8]==[str(i) for i in range(19,11,-1)]
    assert selected[8:]==[str(i) for i in range(8)]
    assert len(set(selected))==16


def provenance_fixture(tmp_path):
    pairs=tmp_path/'pairs';pairs.mkdir()
    payload={'schema':2,'preset':'blemish','size':512,'params':{'blemish':100}}
    signature=evalmod.digest(payload)
    manifest={'schema':2,'teachers':{'blemish':{'signature':signature,'contract':payload}}}
    (pairs/'manifest.json').write_text(json.dumps(manifest))
    for key in ('train-id','val-id'):
        artifacts={}
        for rel in (f'blemish/input/{key}.png',f'blemish/target/{key}.png',f'masks/{key}.png'):
            dest=pairs/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            assert cv2.imwrite(str(dest),np.full((16,16,3),128,np.uint8))
            artifacts[rel]=evalmod.sha(dest)
        commit=pairs/'commits'/f'{key}.json';commit.parent.mkdir(exist_ok=True)
        commit.write_text(json.dumps(dict(schema=2,status='complete',teacher_signatures={'blemish':signature},source_sha256='a'*64,artifacts=artifacts)))
    identity={'manifest':str(pairs/'manifest.json'),'sha256':evalmod.sha(pairs/'manifest.json')}
    contract={'schema_version':1,'preset':'blemish','pairs':str(pairs),'train':['train-id'],'val':['val-id'],'teacher':identity}
    model=tmp_path/'fake.onnx';model.write_bytes(b'fixture-not-executable')
    checkpoint=tmp_path/'fake.pt';checkpoint.write_bytes(b'fixture-checkpoint-not-loaded')
    report={'schema_version':1,'status':'passed','onnx_sha256':evalmod.sha(model),'onnx_bytes':model.stat().st_size,
            'checkpoint':str(checkpoint),'checkpoint_sha256':evalmod.sha(checkpoint),'split_contract':contract,
            'contract_sha256':evalmod.digest(contract),'preset':'blemish','teacher':identity,'teacher_signature':signature}
    rp=model.with_suffix('.onnx.export.json');rp.write_text(json.dumps(report))
    return model,pairs,rp


def test_provenance_accepts_complete_fixture_and_checks_model_hash(tmp_path):
    model,pairs,rp=provenance_fixture(tmp_path)
    report,teacher,ids=evalmod.verify_export(model,pairs)
    assert report['split_contract']['val']==['val-id']
    assert ids['export_report_sha256']==evalmod.sha(rp)
    model.write_bytes(b'tampered-model')
    with pytest.raises(ValueError,match='ONNX hash/size'):
        evalmod.verify_export(model,pairs)


@pytest.mark.parametrize('target',['artifact','teacher','split','checkpoint','degree'])
def test_provenance_rejects_hash_or_endpoint_tampering(tmp_path,target):
    model,pairs,rp=provenance_fixture(tmp_path)
    report=json.loads(rp.read_text())
    if target=='artifact':(pairs/'blemish/target/val-id.png').write_bytes(b'bad')
    elif target=='teacher':(pairs/'manifest.json').write_text('{}')
    elif target=='split':report['split_contract']['val']=['train-id'];rp.write_text(json.dumps(report))
    elif target=='checkpoint':Path(report['checkpoint']).write_bytes(b'changed')
    else:
        manifest=json.loads((pairs/'manifest.json').read_text())
        manifest['teachers']['blemish']['contract']['params']['blemish']=80
        signature=evalmod.digest(manifest['teachers']['blemish']['contract'])
        manifest['teachers']['blemish']['signature']=signature
        (pairs/'manifest.json').write_text(json.dumps(manifest))
        identity={'manifest':str(pairs/'manifest.json'),'sha256':evalmod.sha(pairs/'manifest.json')}
        report['teacher']=identity;report['split_contract']['teacher']=identity
        report['contract_sha256']=evalmod.digest(report['split_contract']);report['teacher_signature']=signature
        rp.write_text(json.dumps(report))
    with pytest.raises(ValueError):evalmod.verify_export(model,pairs)
