"""CPU-only fixtures for training contracts; no ONNX, CUDA session or optimizer run."""
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('training_contracts_module', ROOT / 'train/train_unet.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def teacher_file(tmp_path):
    p = tmp_path / 'teacher.json'
    p.write_text(json.dumps({'teacher_version': 'fixture-v1', 'model_hash': 'fixture'}))
    return p


@pytest.mark.parametrize('n', [2, 20, 50, 300, 350, 401])
def test_small_and_large_splits_never_overlap(tmp_path, n):
    teacher = training.teacher_identity(teacher_file(tmp_path))
    contract = training.prepare_contract(tmp_path / 'run', tmp_path / 'pairs', 'textured',
                                         [str(i) for i in range(n)], 300, 0, 42, teacher, 32)
    assert contract['train'] and contract['val']
    assert not set(contract['train']) & set(contract['val'])
    assert len(contract['train']) + len(contract['val']) == n
    assert json.loads((tmp_path / 'run/split.json').read_text()) == contract


def test_split_is_frozen_when_more_images_arrive(tmp_path):
    teacher = training.teacher_identity(teacher_file(tmp_path))
    args = (tmp_path / 'run', tmp_path / 'pairs', 'textured')
    first = training.prepare_contract(*args, ['a', 'b', 'c', 'd', 'e'], 2, 0, 7, teacher, 32)
    later = training.prepare_contract(*args, ['a', 'b', 'c', 'd', 'e', 'f', 'g'], 100, 1, 99, teacher, 32)
    assert first == later
    assert training.contract_sha(first) == training.contract_sha(later)


def test_reject_changed_teacher_and_legacy_checkpoint(tmp_path):
    path = teacher_file(tmp_path)
    old = training.teacher_identity(path)
    contract = training.prepare_contract(tmp_path / 'run', tmp_path / 'pairs', 'textured',
                                         ['a', 'b'], 1, 0, 0, old, 32)
    training.verify_checkpoint_contract({'contract_sha256': training.contract_sha(contract)}, contract)
    with pytest.raises(ValueError, match='checkpoint'):
        training.verify_checkpoint_contract({'model': {}}, contract)
    changed = dict(contract, teacher={'sha256': 'different'})
    with pytest.raises(ValueError, match='checkpoint'):
        training.verify_checkpoint_contract({'contract_sha256': training.contract_sha(contract)}, changed)
    path.write_text(json.dumps({'teacher_version': 'v2'}))
    with pytest.raises(ValueError, match='teacher'):
        training.prepare_contract(tmp_path / 'run', tmp_path / 'pairs', 'textured',
                                   ['a', 'b'], 1, 0, 0, training.teacher_identity(path), 32)


def test_reject_too_few_and_missing_frozen_pairs(tmp_path):
    teacher = training.teacher_identity(teacher_file(tmp_path))
    with pytest.raises(ValueError, match='complete pairs'):
        training.prepare_contract(tmp_path / 'one', tmp_path, 'x', ['a'], 1, 0, 0, teacher, 32)
    training.prepare_contract(tmp_path / 'run', tmp_path, 'x', ['a', 'b'], 1, 0, 0, teacher, 32)
    with pytest.raises(ValueError, match='missing pairs'):
        training.prepare_contract(tmp_path / 'run', tmp_path, 'x', ['a', 'c'], 1, 0, 0, teacher, 32)


def gaussian_reference(a, b):
    # Independent OpenCV implementation with the same valid support.
    g = cv2.getGaussianKernel(11, 1.5)
    kernel = g @ g.T
    filt = lambda image: cv2.filter2D(image, -1, kernel)[5:-5, 5:-5]
    mx, my = filt(a), filt(b)
    vx = np.maximum(filt(a*a) - mx*mx, 0)
    vy = np.maximum(filt(b*b) - my*my, 0)
    cov = filt(a*b) - mx*my
    return (((2*mx*my + .01**2)*(2*cov + .03**2)) /
            ((mx*mx+my*my+.01**2)*(vx+vy+.03**2))).mean()


def test_local_rgb_ssim_matches_independent_gaussian_reference():
    rng = np.random.default_rng(4)
    a = rng.random((25, 29, 3), dtype=np.float32)
    b = np.clip(a + rng.normal(0, .08, a.shape), 0, 1).astype(np.float32)
    assert abs(training.ssim_np(a, b) - gaussian_reference(a, b)) < 2e-6
    assert training.ssim_np(a, a) == pytest.approx(1.0, abs=2e-6)
    ta = torch.tensor(a.transpose(2, 0, 1)[None], requires_grad=True)
    loss = training.ssim_loss(ta, torch.tensor(b.transpose(2, 0, 1)[None]))
    loss.backward()
    assert torch.isfinite(ta.grad).all()
    assert ta.grad.abs().sum() > 0


def test_rgb_ssim_catches_equal_gray_color_swap():
    a = np.zeros((21, 21, 3), np.float32); a[..., 0] = .8; a[..., 2] = .2
    b = a[..., ::-1].copy()
    assert np.array_equal(a.mean(2), b.mean(2))
    assert training.ssim_np(a, b) < .8


def test_validation_identity_uses_all_images_with_matching_average():
    # Unequal errors and incomplete final batch distinguish macro mean from pooled MSE.
    x = torch.full((3, 3, 16, 16), .5)
    y = x + torch.tensor([.01, .1, .2])[:, None, None, None]
    loader = DataLoader(TensorDataset(x, y, torch.ones((3, 1, 16, 16))), batch_size=2)
    model = torch.nn.Identity(); model.train()
    result = training.evaluate_loader(model, loader, torch.device('cpu'))
    expected = np.mean([-20*math.log10(v) for v in [.01, .1, .2]])
    assert len(result['rows']) == 3
    assert result['identity_psnr'] == pytest.approx(expected, abs=1e-4)
    assert result['psnr'] == result['identity_psnr']
    assert result['ssim'] == result['identity_ssim']
    assert model.training


def test_device_selection_is_explicit_and_fail_closed(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    dev, record = training.select_device('cpu', 'RTX 3080')
    assert dev.type == 'cpu' and record['amp'] is False
    with pytest.raises(ValueError, match='CUDA unavailable'):
        training.select_device('cuda', 'RTX 3080')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda _: SimpleNamespace(name='NVIDIA GeForce RTX 5090', uuid='fixture5090'))
    with pytest.raises(ValueError, match='GPU mismatch'):
        training.select_device('cuda', 'RTX 3080')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda _: SimpleNamespace(name='NVIDIA GeForce RTX 3080', uuid='fixture3080'))
    dev, record = training.select_device('cuda:0', 'RTX 3080')
    assert str(dev) == 'cuda:0' and record['uuid'] == 'fixture3080'
    assert record['visible_devices'] == '1'


def test_small_image_fixture_is_padded_before_center_crop(tmp_path):
    for name in ['input', 'target']:
        folder = tmp_path / 'textured' / name; folder.mkdir(parents=True)
        cv2.imwrite(str(folder / 'small.png'), np.full((13, 20, 3), 128, np.uint8))
    ds = training.PairDataset(tmp_path, 'textured', ['small'], crop=32, train=False, use_masks=False)
    x, y, m = ds[0]
    assert x.shape == y.shape == (3, 32, 32) and m.shape == (1, 32, 32)
    assert torch.equal(x, y) and torch.isfinite(x).all()
    assert m[:, 13:, :].sum() == 0


def committed_fixture(tmp_path, key='ffhq--00001', preset='textured'):
    import hashlib
    payload = {'schema': 2, 'preset': preset, 'models': {'fixture': 'weights-v1'}, 'size': 16}
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                          allow_nan=False).encode()).hexdigest()
    manifest = {'schema': 2, 'teachers': {preset: {'signature': signature, 'contract': payload}}}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    artifacts = {}
    for rel in [f'{preset}/input/{key}.png', f'{preset}/target/{key}.png', f'masks/{key}.png']:
        path = tmp_path / rel; path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((16, 16), 255, np.uint8) if rel.startswith('masks/') else np.full((16, 16, 3), 128, np.uint8)
        assert cv2.imwrite(str(path), image)
        artifacts[rel] = training.file_sha(path)
    (tmp_path / 'commits').mkdir(exist_ok=True)
    path = tmp_path / 'commits' / (key + '.json')
    record = {'schema': 2, 'status': 'complete', 'teacher_signatures': {preset: signature},
              'source_sha256': 'a'*64, 'artifacts': artifacts}
    path.write_text(json.dumps(record))
    return path, record


def test_schema2_only_enumerates_complete_commits(tmp_path):
    path, record = committed_fixture(tmp_path)
    # Fully visible PNGs without their commit must not enter training.
    import shutil
    for name in ['input', 'target']:
        shutil.copyfile(tmp_path / f'textured/{name}/ffhq--00001.png',
                        tmp_path / f'textured/{name}/uncommitted.png')
    assert training.list_pairs(tmp_path, 'textured') == ['ffhq--00001']
    record['status'] = 'skipped-skinless'
    path.write_text(json.dumps(record))
    assert training.list_pairs(tmp_path, 'textured') == []


@pytest.mark.parametrize('artifact', ['textured/input/ffhq--00001.png',
                                     'textured/target/ffhq--00001.png', 'masks/ffhq--00001.png'])
def test_schema2_checks_all_three_artifact_hashes(tmp_path, artifact):
    committed_fixture(tmp_path)
    assert training.list_pairs(tmp_path, 'textured')
    (tmp_path / artifact).write_bytes(b'changed-or-partial')
    with pytest.raises(ValueError, match='artifact missing/hash mismatch'):
        training.list_pairs(tmp_path, 'textured')


def test_schema2_complete_commit_missing_mask_is_rejected(tmp_path):
    path, record = committed_fixture(tmp_path)
    record['artifacts'].pop('masks/ffhq--00001.png')
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='artifact missing/hash mismatch'):
        training.list_pairs(tmp_path, 'textured')


def test_schema2_signature_and_source_provenance_are_required(tmp_path):
    path, record = committed_fixture(tmp_path)
    record['teacher_signatures']['textured'] = 'old-version'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='teacher signature/schema mismatch'):
        training.list_pairs(tmp_path, 'textured')
    path, record = committed_fixture(tmp_path)
    record.pop('source_sha256'); path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='source hash'):
        training.list_pairs(tmp_path, 'textured')
    committed_fixture(tmp_path)
    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    manifest['teachers']['textured']['contract']['size'] = 32
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='manifest teacher contract/signature mismatch'):
        training.list_pairs(tmp_path, 'textured')


def test_legacy_pairs_are_explicitly_diagnostic_only(tmp_path):
    for name in ['input', 'target']:
        path = tmp_path / 'textured' / name; path.mkdir(parents=True)
        (path / 'old.png').write_bytes(b'legacy-file-presence-only')
    with pytest.warns(RuntimeWarning, match='LEGACY DIAGNOSTIC ONLY'):
        assert training.list_pairs(tmp_path, 'textured') == ['old']


@pytest.mark.parametrize('bad', ['nan', 'inf', '-inf', '-0.01', 'not-a-number'])
def test_effect_arguments_reject_nonfinite_negative_values(bad):
    import argparse
    with pytest.raises(argparse.ArgumentTypeError, match='finite and nonnegative'):
        training.finite_nonnegative(bad)


def test_effect_arguments_accept_zero_and_positive():
    assert training.finite_nonnegative('0') == 0
    assert training.finite_nonnegative('15') == 15


def test_effect_zero_weight_preserves_old_normalized_l1():
    g = torch.Generator().manual_seed(29)
    x, y, p = [torch.rand((2, 3, 12, 13), generator=g) for _ in range(3)]
    m = torch.rand((2, 1, 12, 13), generator=g)
    w = .3 + .7*m
    old = (((p-y).abs()*w).sum((1, 2, 3)) / (w.sum((1, 2, 3))*3)).mean()
    assert training.weighted_retouch_l1(p, y, x, m, effect_weight=0) == old


def test_single_changed_channel_weights_all_rgb_and_normalizes_actual_mass():
    x = torch.zeros((1, 3, 1, 2))
    y = x.clone(); y[0, 0, 0, 0] = 1  # only red changed at the first pixel
    p = y.clone(); p[..., 0] += .3; p[..., 1] += .1
    m = torch.ones((1, 1, 1, 2))
    changed = training.changed_mask(x, y, .5)
    assert changed.shape == (1, 1, 1, 2)
    assert changed.tolist() == [[[[True, False]]]]
    # First pixel weight4 over every RGB channel; second weight1, sumweight=5.
    loss = training.weighted_retouch_l1(p, y, x, m, effect_weight=3, effect_threshold=.5)
    assert float(loss) == pytest.approx((.3*4 + .1)/5)
    p.requires_grad_()
    training.weighted_retouch_l1(p, y, x, m, 3, .5).backward()
    assert p.grad.shape == p.shape and torch.isfinite(p.grad).all()


def test_effect_threshold_is_strict_and_sparse_images_do_not_dilute_metrics():
    x = torch.zeros((2, 3, 16, 16))
    y = x.clone(); y[0, 0, 0, 0] = .5
    assert not training.changed_mask(x, y, .5).any()
    model = torch.nn.Identity()
    dl = DataLoader(TensorDataset(x, y, torch.ones((2, 1, 16, 16))), batch_size=1)
    result = training.evaluate_loader(model, dl, torch.device('cpu'), effect_threshold=.25)
    assert result['effect_pixels'] == 1
    assert result['effect_mae'] == pytest.approx(.5/3)
    assert result['identity_effect_mae'] == result['effect_mae']
    assert result['psnr'] == result['identity_psnr']
    empty = training.evaluate_loader(model, dl, torch.device('cpu'), effect_threshold=.5)
    assert empty['effect_pixels'] == 0
    assert empty['effect_mae'] is None and empty['identity_effect_mae'] is None
    assert empty['psnr'] == result['psnr']


def test_effect_metric_distinguishes_corrector_from_identity():
    x = torch.zeros((1, 3, 16, 16)); y = x.clone(); y[:, :, 5, 5] = .6
    class Corrector(torch.nn.Module):
        def forward(self, image):
            output = image.clone(); output[:, :, 5, 5] += .6
            return output
    dl = DataLoader(TensorDataset(x, y, torch.ones((1, 1, 16, 16))), batch_size=1)
    result = training.evaluate_loader(Corrector(), dl, torch.device('cpu'))
    assert result['effect_pixels'] == 1 and result['effect_mae'] == 0
    assert result['identity_effect_mae'] == pytest.approx(.6)


@pytest.mark.parametrize('bad', ['nan', 'inf', '-1', '1.01'])
def test_effect_crop_probability_rejects_invalid_values(bad):
    import argparse
    with pytest.raises(argparse.ArgumentTypeError): training.finite_probability(bad)


def test_change_guided_origin_places_changed_pixel_in_central_half():
    import random
    source=np.zeros((128,128,3),np.uint8)
    target=source.copy();target[77,61,2]=200
    origins=[]
    rng=random.Random(17)
    for _ in range(100):
        y,x=training.crop_origin(source,target,32,1,.01,rng)
        assert 8 <= 77-y <= 23 and 8 <= 61-x <= 23
        assert 0 <= y <= 96 and 0 <= x <= 96
        origins.append((y,x))
    assert len(set(origins)) > 10
    target=source.copy();target[0,0]=255
    y,x=training.crop_origin(source,target,32,1,.01,random.Random(9))
    assert y == x == 0  # edge change remains inside legal crop, cannot be centered


def test_no_change_and_disabled_sampling_fall_back_to_uniform():
    import random
    source=np.zeros((64,64,3),np.uint8)
    rng=random.Random(4)
    origins=[training.crop_origin(source,source,16,1,.01,rng) for _ in range(100)]
    assert min(y for y,x in origins)<10 and max(y for y,x in origins)>38
    assert min(x for y,x in origins)<10 and max(x for y,x in origins)>38
    rng1,rng2=random.Random(23),random.Random(23)
    actual=training.crop_origin(source,source,16,0,.01,rng1)
    assert actual==(rng2.randint(0,48),rng2.randint(0,48))


def test_dataset_changed_crop_alignment_and_validation_unchanged(tmp_path):
    import random
    source=np.zeros((64,64,3),np.uint8)
    target=source.copy();target[8,8,0]=255
    for name,image in [('input',source),('target',target)]:
        folder=tmp_path/'blemish'/name;folder.mkdir(parents=True)
        cv2.imwrite(str(folder/'fixture.png'),image)
    masks=tmp_path/'masks';masks.mkdir();mask=np.zeros((64,64),np.uint8);mask[8,8]=255
    cv2.imwrite(str(masks/'fixture.png'),mask)
    random.seed(88)
    train=training.PairDataset(tmp_path,'blemish',['fixture'],16,True,effect_crop_prob=1)
    x,y,m=train[0]
    assert (y-x).abs().sum()>0
    assert torch.equal(((y-x).abs().amax(0)>0), m[0]>0)
    # Validation ignores effect-sampling options, retains center crop (edge effect absent).
    val=training.PairDataset(tmp_path,'blemish',['fixture'],16,False,effect_crop_prob=1)
    vx,vy,vm=val[0]
    assert torch.equal(vx,vy) and vm.sum()==0


def test_sampling_contract_defaults_unchanged_and_mismatch_refused(tmp_path):
    teacher=training.teacher_identity(teacher_file(tmp_path))
    args=(tmp_path/'run',tmp_path/'pairs','blemish',['a','b','c','d','e'],1,0,0,teacher,16)
    default=training.prepare_contract(*args)
    assert 'sampling' not in default
    config={'kind':'changed_pixel_central50','probability':.8,'threshold':1/255}
    with pytest.raises(ValueError,match='sampling'):
        training.prepare_contract(*args,sampling=config)
    new_args=(tmp_path/'effect-run',)+args[1:]
    configured=training.prepare_contract(*new_args,sampling=config)
    assert configured['sampling']==config
    with pytest.raises(ValueError,match='sampling'):
        training.prepare_contract(*new_args)


def test_checkpoint_metric_selector_direction_and_undefined():
    assert training.score_improved(30,29,'psnr')
    assert not training.score_improved(29,30,'psnr')
    assert training.score_improved(.01,.02,'effect_mae')
    assert not training.score_improved(.02,.01,'effect_mae')
    assert training.score_improved(.01,None,'effect_mae')
    assert not training.score_improved(None,None,'effect_mae')
    assert not training.score_improved(float('nan'),None,'effect_mae')
    assert training.selection_score({'psnr':33,'effect_mae':.01},'effect_mae')==.01
    assert training.selection_score({'psnr':33,'effect_mae':None},'effect_mae') is None



def test_group_split_keeps_both_eyes_together_and_freezes_mapping(tmp_path):
    teacher=training.teacher_identity(teacher_file(tmp_path))
    groups={f'ffhq--{i:05d}--{side}':f'ffhq--{i:05d}' for i in range(8) for side in ('left','right')}
    args=(tmp_path/'run',tmp_path/'pairs','hxs',list(groups),5,0,19,teacher,128)
    contract=training.prepare_contract(*args,source_groups=groups)
    train,val=contract['train'],contract['val']
    assert not {groups[key] for key in train}&{groups[key] for key in val}
    assert abs(len(val)-5)<=1 and train and val
    assert contract['source_groups']=={key:groups[key] for key in sorted(train+val)}
    assert contract['source_groups_sha256']==training.contract_sha(contract['source_groups'])
    assert training.prepare_contract(*args,source_groups=groups)==contract
    changed=dict(groups);changed[train[0]]='different'
    with pytest.raises(ValueError,match='mapping changed'):
        training.prepare_contract(*args,source_groups=changed)
    with pytest.raises(ValueError,match='group split mode'):
        training.prepare_contract(*args)
    path=tmp_path/'run/split.json';tampered=json.loads(path.read_text())
    tampered['source_groups_sha256']='tampered';path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError,match='group signature'):
        training.prepare_contract(*args,source_groups=groups)


def test_group_split_requires_two_groups_and_group_per_pair(tmp_path):
    teacher=training.teacher_identity(teacher_file(tmp_path))
    args=(tmp_path/'run',tmp_path/'pairs','hxs',['left','right'],1,0,0,teacher,128)
    with pytest.raises(ValueError,match='two distinct'):
        training.prepare_contract(*args,source_groups={'left':'same','right':'same'})
    with pytest.raises(ValueError,match='nonempty source_group_id'):
        training.prepare_contract(*args,source_groups={'left':'a'})
    with pytest.raises(ValueError,match='nonempty source_group_id'):
        training.prepare_contract(*args,source_groups={'left':'a','right':'  '})


def test_verified_commit_group_id_required_only_when_requested(tmp_path):
    path,record=committed_fixture(tmp_path)
    assert training.list_pairs(tmp_path,'textured')==['ffhq--00001']
    with pytest.raises(ValueError,match='source_group_id'):
        training.list_pairs(tmp_path,'textured',source_groups={})
    record['source_group_id']='ffhq--00001';path.write_text(json.dumps(record))
    groups={}
    assert training.list_pairs(tmp_path,'textured',source_groups=groups)==['ffhq--00001']
    assert groups=={'ffhq--00001':'ffhq--00001'}
    (tmp_path/'textured/input/ffhq--00001.png').write_bytes(b'bad')
    with pytest.raises(ValueError,match='hash mismatch'):
        training.list_pairs(tmp_path,'textured',source_groups={})


def test_group_mode_disabled_leaves_default_contract_unchanged(tmp_path):
    teacher=training.teacher_identity(teacher_file(tmp_path))
    args=(tmp_path/'run',tmp_path/'pairs','hxs',[str(i) for i in range(10)],3,0,23,teacher,128)
    contract=training.prepare_contract(*args)
    import random
    expected=sorted(args[3]);random.Random(23).shuffle(expected)
    assert contract['val']==expected[:2] and contract['train']==expected[2:]
    assert 'source_groups' not in contract and 'source_groups_sha256' not in contract
    with pytest.raises(ValueError,match='group split mode'):
        training.prepare_contract(*args,source_groups={key:key for key in args[3]})



def warmstart_fixture(tmp_path):
    import hashlib
    payload=dict(schema=2,preset='textured',params={'textured_smooth':70},size=512,
                 source_sha256={'retouch':'a'*64,'runtime':'b'*64},models={'textured_skin_smoothing':'c'*64})
    teacher_path=tmp_path/'manifest.json'
    teacher_path.write_text(json.dumps({'schema':2,'teachers':{'textured':{
        'contract':payload,'signature':training.contract_sha(payload)}}}))
    teacher=training.teacher_identity(teacher_path)
    source=tmp_path/'old/ckpt/best.pt';source.parent.mkdir(parents=True)
    model=training.LightUNet(base=2,residual_scale=.1)
    contract=dict(schema_version=1,preset='textured',pairs=str(tmp_path/'pairs'),crop=128,
                  train=['a','b'],val=['c'],teacher=teacher,sampling={'kind':'old-sampling'})
    ck=dict(model=model.state_dict(),args=dict(base=2,residual_scale=.1,preset='textured',crop=128),
            contract=contract,contract_sha256=training.contract_sha(contract),epoch=5,step=10,
            opt={'fixture-old-optimizer':True},best=40)
    torch.save(ck,source)
    return ck,dict(source_path=source,out=tmp_path/'new',pairs=tmp_path/'pairs',preset='textured',
                   teacher=teacher,crop=512,base=2,residual_scale=.1,verified_ids=['a','b','c','new-data'])


def test_warmstart_keeps_exact_ids_teacher_allows_crop_sampling(tmp_path):
    ck,kw=warmstart_fixture(tmp_path)
    contract,info=training.warmstart_contract(ck,**kw)
    assert contract['train']==['a','b'] and contract['val']==['c']
    assert contract['teacher']==ck['contract']['teacher'] and contract['crop']==512
    assert 'sampling' not in contract and ck['contract']['crop']==128
    assert info['source_checkpoint_sha256']==training.file_sha(kw['source_path'])
    assert info['mode'].startswith('weights-only')
    assert 'opt' not in info and info['source_epoch']==5
    new_sampling={'kind':'new','probability':.8}
    contract,_=training.warmstart_contract(ck,**kw,sampling=new_sampling)
    assert contract['sampling']==new_sampling


@pytest.mark.parametrize('field,value,message',[
    ('base',4,'architecture'),('residual_scale',.2,'architecture'),
    ('preset','neutral_gray','preset/teacher'),('teacher',{'sha256':'bad'},'preset/teacher'),
    ('verified_ids',['a','c'],'missing/uncommitted'),
])
def test_warmstart_rejects_wrong_teacher_architecture_ids(tmp_path,field,value,message):
    ck,kw=warmstart_fixture(tmp_path);kw[field]=value
    with pytest.raises(ValueError,match=message):training.warmstart_contract(ck,**kw)


def test_warmstart_rejects_noncompleted_or_same_existing_output(tmp_path):
    ck,kw=warmstart_fixture(tmp_path)
    ck['epoch']=0
    with pytest.raises(ValueError,match='training epoch'):training.warmstart_contract(ck,**kw)
    ck['epoch']=5;kw['out']=tmp_path/'old'
    with pytest.raises(ValueError,match='new empty output'):training.warmstart_contract(ck,**kw)
    kw['out']=tmp_path/'nonempty';kw['out'].mkdir();(kw['out']/'old.txt').write_text('existing')
    with pytest.raises(ValueError,match='new empty output'):training.warmstart_contract(ck,**kw)


def test_warmstart_group_mapping_must_remain_unchanged(tmp_path):
    ck,kw=warmstart_fixture(tmp_path)
    groups={'a':'face1','b':'face1','c':'face2'}
    ck['contract']['source_groups']=groups
    ck['contract']['source_groups_sha256']=training.contract_sha(groups)
    ck['contract_sha256']=training.contract_sha(ck['contract'])
    with pytest.raises(ValueError,match='group mapping'):training.warmstart_contract(ck,**kw)
    contract,_=training.warmstart_contract(ck,**kw,source_groups=groups)
    assert contract['source_groups']==groups
    altered=dict(groups,c='face1')
    with pytest.raises(ValueError,match='group mapping'):training.warmstart_contract(ck,**kw,source_groups=altered)
