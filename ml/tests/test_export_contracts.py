"""CPU fixtures for export contracts, not trained checkpoints or training results.

Fixtures manufacture state_dicts only to test architecture parsing/loading. No fixture
is passed to formal export and no produced file is advertised as trained weights.
"""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('export_unet', ROOT / 'train/export_unet.py')
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


@pytest.fixture
def contract_fixture(tmp_path):
    teacher_payload = dict(schema=2, preset='textured', params={'textured_smooth': 70, 'max_side': None},
                           source_sha256={'retouch': 'a'*64, 'runtime': 'b'*64},
                           models={'textured_skin_smoothing': 'c'*64, 'skin_full_seg': 'd'*64}, size=512)
    manifest = dict(schema=2, teachers={'textured': dict(contract=teacher_payload,
                                                       signature=exp.canonical_sha(teacher_payload))})
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    contract = dict(schema_version=1, preset='textured', pairs=str(tmp_path / 'pairs-v2'), crop=384,
                    teacher=dict(manifest=str(manifest_path), sha256=exp.file_sha(manifest_path)),
                    train=['ffhq--a', 'ffhq--b'], val=['ffhq--c'], seed=0,
                    metrics='mean_per_image_psnr_rgb; local_ssim_rgb_11_sigma1.5_valid')
    # Small architecture fixture is untrained; epoch/step fields exercise parser constraints only.
    model = exp.LightUNet(base=2, residual_scale=.125)
    return dict(model=model.state_dict(), args=dict(base=2, residual_scale=.125, preset='textured', crop=384),
                contract=contract, contract_sha256=exp.canonical_sha(contract), epoch=1, step=2)


def rehash(ck):
    ck['contract_sha256'] = exp.canonical_sha(ck['contract'])
    return ck


def test_legacy_checkpoint_rejected():
    with pytest.raises(ValueError, match='legacy'):
        exp.validate_checkpoint({'model': {}, 'args': {'base': 32}})


def test_frozen_contract_identity_and_architecture(contract_fixture):
    identity = exp.validate_checkpoint(contract_fixture)
    assert identity['architecture'] == dict(name='LightUNet', in_ch=3, out_ch=3, base=2, residual_scale=.125)
    assert identity['teacher']['sha256'] == exp.file_sha(Path(identity['teacher']['manifest']))
    model = exp.build_model(contract_fixture)
    assert model.residual_scale == .125
    assert model.e1[0].out_channels == 2
    assert not model.training


@pytest.mark.parametrize('mutation, message', [
    (lambda c: c.pop('contract_sha256'), 'legacy'),
    (lambda c: c['contract']['train'].append('altered'), 'SHA-256 mismatch'),
    (lambda c: c['args'].__setitem__('preset', 'neutral_gray'), 'preset/crop'),
    (lambda c: c['args'].__setitem__('base', 0), 'base channels'),
    (lambda c: c['args'].__setitem__('residual_scale', float('nan')), 'residual_scale'),
    (lambda c: c.__setitem__('step', 0), 'training step'),
])
def test_checkpoint_parser_rejects_invalid(contract_fixture, mutation, message):
    ck = copy.deepcopy(contract_fixture)
    mutation(ck)
    with pytest.raises(ValueError, match=message): exp.validate_checkpoint(ck)


def test_split_overlap_and_duplicates_rejected(contract_fixture):
    ck = copy.deepcopy(contract_fixture)
    ck['contract']['val'] = ['ffhq--a']
    with pytest.raises(ValueError, match='overlap'): exp.validate_checkpoint(rehash(ck))
    ck = copy.deepcopy(contract_fixture)
    ck['contract']['train'] *= 2
    with pytest.raises(ValueError, match='unique'): exp.validate_checkpoint(rehash(ck))


def test_external_manifest_missing_changed_or_legacy(contract_fixture):
    ck = copy.deepcopy(contract_fixture)
    manifest = Path(ck['contract']['teacher']['manifest'])
    manifest.write_text('{}')
    with pytest.raises(ValueError, match='missing/changed'): exp.validate_checkpoint(ck)
    ck['contract']['teacher']['sha256'] = exp.file_sha(manifest)
    with pytest.raises(ValueError, match='legacy teacher'): exp.validate_checkpoint(rehash(ck))
    manifest.unlink()
    with pytest.raises(ValueError, match='missing/changed'): exp.validate_checkpoint(ck)


def test_teacher_payload_hash_rejected(contract_fixture):
    ck = copy.deepcopy(contract_fixture)
    path = Path(ck['contract']['teacher']['manifest'])
    content = json.loads(path.read_text())
    content['teachers']['textured']['contract']['size'] = 256
    path.write_text(json.dumps(content))
    ck['contract']['teacher']['sha256'] = exp.file_sha(path)
    with pytest.raises(ValueError, match='preset signature mismatch'): exp.validate_checkpoint(rehash(ck))


def test_build_model_strict_weights_and_unclamped_forward(contract_fixture):
    ck = copy.deepcopy(contract_fixture)
    ck['model'].pop('head.bias')
    with pytest.raises(RuntimeError, match='Missing key'): exp.build_model(ck)
    ck = copy.deepcopy(contract_fixture)
    ck['model']['head.bias'].fill_(16)
    ck['model']['head.weight'].zero_()
    net = exp.build_model(ck)
    with torch.inference_mode():
        output = net(torch.ones(1, 3, 32, 48))
    assert output.shape == (1, 3, 32, 48)
    assert float(output.min()) > 1  # original forward preserved: NO clamp added
    ck['model']['head.bias'][0] = float('nan')
    with pytest.raises(ValueError, match='nonfinite'): exp.build_model(ck)


def test_cpu_ort_probe_contract_with_fake_session(monkeypatch):
    """Fake CPU identity fixture tests the probe harness, not export/model quality."""
    import onnxruntime as ort
    seen = []
    class FakeSession:
        def __init__(self, path, opts, providers):
            assert providers == ['CPUExecutionProvider']
        def run(self, names, feeds):
            assert names == ['output'] and set(feeds) == {'input'}
            seen.append(feeds['input'].shape)
            return [feeds['input'].copy()]
    monkeypatch.setattr(ort, 'InferenceSession', FakeSession)
    rows = exp.numerical_checks(torch.nn.Identity(), Path('fake-not-an-export.onnx'))
    assert seen == [(1, 3, 256, 256), (1, 3, 320, 384)]
    assert all(r['max_abs'] == 0 and r['mean_abs'] == 0 for r in rows)


def test_numerical_mismatch_fails_closed(monkeypatch):
    import onnxruntime as ort
    class BadSession:
        def __init__(self, *args, **kwargs): pass
        def run(self, names, feeds): return [feeds['input'] + .01]
    monkeypatch.setattr(ort, 'InferenceSession', BadSession)
    with pytest.raises(ValueError, match='fidelity failure'):
        exp.numerical_checks(torch.nn.Identity(), Path('fake-not-an-export.onnx'))


def test_export_legacy_creates_no_output(tmp_path):
    # This is explicitly a legacy fixture, never a pretend training artifact.
    path = tmp_path / 'legacy-fixture.pt'
    torch.save({'model': {}}, path)
    out = tmp_path / 'export.onnx'
    with pytest.raises(ValueError, match='legacy'): exp.export(path, out)
    assert not out.exists() and not out.with_suffix('.onnx.export.json').exists()



def feature_fixture(checkpoint, preset):
    ck=copy.deepcopy(checkpoint)
    policy=exp.FEATURE_POLICIES[preset]
    ck['args']['preset']=preset;ck['contract']['preset']=preset
    payload=dict(schema=2,preset=preset,params={name:100 for name in policy['degree_fields']},
                 source_sha256={name:'a'*64 for name in policy['sources']},
                 models={name:'b'*64 for name in policy['models']},size=policy['size'])
    if preset == 'body_skin_unify':
        payload['params']['twice_alpha']=1
        payload.update(channel_order='RGBengineering',
            mask_adaptation='SKIN_FULL SDK32 scene-resize/crop; body/full intersector stored mask',
            mathematics='two native LUT stages; explicit engineering adaptation',
            source_pairs_manifest_sha256='c'*64,generator_sha256='d'*64)
    return bind_payload(ck,payload)


def bind_payload(ck,payload):
    path=Path(ck['contract']['teacher']['manifest'])
    path.write_text(json.dumps(dict(schema=2,teachers={payload['preset']:{
        'contract':payload,'signature':exp.canonical_sha(payload)}})))
    ck['contract']['teacher']['sha256']=exp.file_sha(path)
    return rehash(ck)


def read_payload(ck):
    return json.loads(Path(ck['contract']['teacher']['manifest']).read_text())['teachers'][ck['args']['preset']]['contract']


@pytest.mark.parametrize('preset',list(exp.FEATURE_POLICIES))
def test_explicit_feature_teacher_policy_passes(contract_fixture,preset):
    ck=feature_fixture(contract_fixture,preset)
    identity=exp.validate_checkpoint(ck)
    assert identity['preset']==preset
    assert 'retouch' not in read_payload(ck)['source_sha256']


@pytest.mark.parametrize('preset',list(exp.FEATURE_POLICIES))
@pytest.mark.parametrize('kind',['source','source_extra','model','degree','size','bad_hash'])
def test_explicit_feature_teacher_policy_rejects_missing_or_unapproved(contract_fixture,preset,kind):
    ck=feature_fixture(contract_fixture,preset);payload=read_payload(ck)
    if kind=='source':payload['source_sha256'].pop(sorted(exp.FEATURE_POLICIES[preset]['sources'])[0])
    elif kind=='source_extra':payload['source_sha256']['arbitrary_teacher']='a'*64
    elif kind=='model':payload['models'].pop(sorted(exp.FEATURE_POLICIES[preset]['models'])[0])
    elif kind=='degree':payload['params'][sorted(exp.FEATURE_POLICIES[preset]['degree_fields'])[0]]=80
    elif kind=='size':payload['size']=128
    else:payload['source_sha256'][sorted(payload['source_sha256'])[0]]='not-sha'
    bind_payload(ck,payload)
    with pytest.raises(ValueError):exp.validate_checkpoint(ck)


def test_eye_hxs_allows_only_actual_finite_extra_source_keys(contract_fixture):
    ck=feature_fixture(contract_fixture,'eye_hxs');payload=read_payload(ck)
    payload['source_sha256'].update(generator='c'*64,parser_rust='d'*64)
    bind_payload(ck,payload)
    assert exp.validate_checkpoint(ck)['preset']=='eye_hxs'
    payload['source_sha256']['retouch']='e'*64;bind_payload(ck,payload)
    with pytest.raises(ValueError,match='source policy'):
        exp.validate_checkpoint(ck)


def test_legacy_source_set_not_relaxed_and_unknown_feature_rejected(contract_fixture):
    ck=copy.deepcopy(contract_fixture);payload=read_payload(ck)
    payload['source_sha256']['face_tone']='c'*64;bind_payload(ck,payload)
    with pytest.raises(ValueError,match='runtime/retouch'):
        exp.validate_checkpoint(ck)
    payload['source_sha256']={'retouch':'a'*64,'runtime':'b'*64}
    payload['preset']='arbitrary';ck['args']['preset']='arbitrary';ck['contract']['preset']='arbitrary'
    bind_payload(ck,payload)
    with pytest.raises(ValueError,match='unsupported teacher preset policy'):
        exp.validate_checkpoint(ck)


def grouped_fixture(ck):
    ck=copy.deepcopy(ck)
    ck['contract']['source_groups']={key:'group-'+key for key in ck['contract']['train']+ck['contract']['val']}
    ck['contract']['source_groups_sha256']=exp.canonical_sha(ck['contract']['source_groups'])
    return rehash(ck)


def test_export_group_mapping_hash_and_shared_source_leakage(contract_fixture):
    ck=grouped_fixture(contract_fixture)
    assert exp.validate_checkpoint(ck)['split_contract']['source_groups']
    ck['contract']['source_groups_sha256']='a'*64;rehash(ck)
    with pytest.raises(ValueError,match='group mapping/hash'):
        exp.validate_checkpoint(ck)
    ck=grouped_fixture(contract_fixture)
    groups=ck['contract']['source_groups'];groups[ck['contract']['val'][0]]=groups[ck['contract']['train'][0]]
    ck['contract']['source_groups_sha256']=exp.canonical_sha(groups);rehash(ck)
    with pytest.raises(ValueError,match='source group leakage'):
        exp.validate_checkpoint(ck)
    ck=grouped_fixture(contract_fixture);ck['contract']['source_groups'].pop(ck['contract']['val'][0])
    ck['contract']['source_groups_sha256']=exp.canonical_sha(ck['contract']['source_groups']);rehash(ck)
    with pytest.raises(ValueError,match='group membership'):
        exp.validate_checkpoint(ck)


@pytest.mark.parametrize('mutation', ['sdk101','doublealpha','degree','channel','mask','generator','source_pairs','corehash'])
def test_native_body_skin_unify_rejects_wrong_specific_contract(contract_fixture,mutation):
    ck=feature_fixture(contract_fixture,'body_skin_unify');payload=read_payload(ck)
    if mutation=='sdk101':
        payload['models'].pop('native_body_skin_unify_v17');payload['models']['body_color']='e'*64
    elif mutation=='doublealpha':payload['params']['twice_alpha']=2
    elif mutation=='degree':payload['params']['degree']=99
    elif mutation=='channel':payload['channel_order']='BGR'
    elif mutation=='mask':payload['mask_adaptation']='arbitrary global mask'
    elif mutation=='generator':payload['generator_sha256']='invalid'
    elif mutation=='source_pairs':payload.pop('source_pairs_manifest_sha256')
    else:payload['source_sha256']['body_tone']='not-sha'
    bind_payload(ck,payload)
    with pytest.raises(ValueError):exp.validate_checkpoint(ck)
