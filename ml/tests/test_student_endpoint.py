"""CPU-only fixtures for validated strength-100 student endpoint display.

No real ORT session, GPU, downloads, dependencies, or training are started here.
The fixture follows the actual v4 export report and immutable schema-2 teacher fields.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from turing_sdk.student import PreparedEndpoint, StudentEndpointModel


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


def make_artifacts(folder, preset='textured', strength=100):
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / 'student.onnx'
    model_path.write_bytes(b'fake ONNX bytes: fixtures never construct a real ORT session')
    params = dict(neutral_gray=0.0, textured_smooth=0.0, blemish=0.0, qxc=0.0,
                  hand_neutral_gray=0.0, uniform_skin_tone=0.0,
                  blend_mode='linear_light_opaque_candidate', protect=True)
    params[{'textured': 'textured_smooth', 'neutral_gray': 'neutral_gray', 'blemish': 'blemish'}[preset]] = strength
    payload = dict(schema=2, preset=preset, size=512, params=params,
                   models={'teacher': '2' * 64, 'skin_full_seg': '3' * 64},
                   source_sha256={'retouch': '4' * 64, 'runtime': '5' * 64})
    if preset == 'blemish':
        payload['models'] = {'blemish': '2' * 64, 'lama_inpaint': '6' * 64, 'skin_full_seg': '3' * 64}
        payload['teacher_validation'] = None
        base_signature = canonical_sha(payload)
        evidence = folder / 'research_review_fixture.json'
        write_json(evidence, {'fixture_only': True, 'scope': 'not actual student/teacher qualification'})
        payload['teacher_validation'] = dict(validated=True, degree=100,
            evidence=[dict(path=str(evidence), sha256=file_sha(evidence))],
            teacher_signatures={'blemish': base_signature},
            scope='fixture-only reproduction of research-attestation structure')
    entry = dict(contract=payload, signature=canonical_sha(payload))
    manifest_path = folder / 'teacher_manifest.json'
    write_json(manifest_path, dict(schema=2, teachers={preset: entry}))
    identity = dict(manifest=str(manifest_path), sha256=file_sha(manifest_path))
    split = dict(schema_version=1, preset=preset, teacher=identity, crop=384,
                 train=['ffhq--00001'], val=['ffhq--00002'])
    report = dict(schema_version=1, status='passed', preset=preset, epoch=40, step=100,
                  onnx=str(model_path), onnx_bytes=model_path.stat().st_size,
                  onnx_sha256=file_sha(model_path), checkpoint_sha256='1' * 64,
                  teacher=identity, teacher_signature=entry['signature'],
                  split_contract=split, contract_sha256=canonical_sha(split),
                  architecture=dict(name='LightUNet', in_ch=3, out_ch=3, base=32, residual_scale=.1),
                  tensor_contract=dict(input='float32 NCHW RGB [0,1]',
                                       output='raw LightUNet.forward, unclamped',
                                       recommended_spatial_multiple=16,
                                       dynamic_axes=['batch', 'height', 'width']),
                  numerical_validation=dict(provider='CPUExecutionProvider', max_abs_tolerance=1e-4,
                                            probes=[dict(input_shape=[1, 3, 256, 256],
                                                         output_shape=[1, 3, 256, 256],
                                                         max_abs=1e-7, mean_abs=1e-9)]))
    report_path = Path(str(model_path) + '.export.json')
    write_json(report_path, report)
    return SimpleNamespace(model=model_path, report_path=report_path, report=report,
                           manifest=manifest_path, entry=entry, payload=payload)


def rewrite_teacher(artifacts):
    """Keep cryptographic links consistent so semantic-contract rejections are exercised."""
    entry = artifacts.entry
    entry['signature'] = canonical_sha(entry['contract'])
    preset = artifacts.report['preset']
    write_json(artifacts.manifest, dict(schema=2, teachers={preset: entry}))
    identity = dict(manifest=str(artifacts.manifest), sha256=file_sha(artifacts.manifest))
    artifacts.report['teacher'] = identity
    artifacts.report['split_contract']['teacher'] = identity
    artifacts.report['teacher_signature'] = entry['signature']
    artifacts.report['contract_sha256'] = canonical_sha(artifacts.report['split_contract'])
    write_json(artifacts.report_path, artifacts.report)


class FakeFactory:
    def __init__(self, prediction=None):
        self.created = []
        self.calls = []
        self.prediction = prediction or (lambda tensor: tensor.copy() + np.float32(.2))
        self.input = SimpleNamespace(name='input', type='tensor(float)', shape=['batch', 3, 'height', 'width'])
        self.output = SimpleNamespace(name='output', type='tensor(float)', shape=['batch', 3, 'height', 'width'])

    def __call__(self, path, *, providers):
        self.created.append((path, providers))
        return self

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]

    def run(self, names, feeds):
        self.calls.append((names, {key: value.copy() for key, value in feeds.items()}))
        return [self.prediction(feeds['input'])]


@pytest.fixture
def artifacts(tmp_path):
    return make_artifacts(tmp_path)


def load(artifacts, factory=None, **kwargs):
    return StudentEndpointModel(artifacts.model, preset=artifacts.report['preset'],
                                session_factory=factory or FakeFactory(), **kwargs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_degree_zero_exact_copy_without_session(artifacts, dtype):
    factory = FakeFactory()
    model = load(artifacts, factory)
    assert model.session_loaded is False
    # Float64 values are kept exactly at degree0, although the network consumes float32.
    image = np.random.default_rng(11).random((7, 13, 3)).astype(dtype)
    before = image.copy()
    out = model.process(image, 0)
    assert out.dtype == image.dtype
    np.testing.assert_array_equal(out, image)
    assert not np.shares_memory(out, image)
    out[0, 0, 0] = 0
    np.testing.assert_array_equal(image, before)
    assert not factory.created and not factory.calls


@pytest.mark.parametrize('shape', [(1, 1, 3), (17, 35, 3), (16, 32, 3), (5, 67, 3)])
def test_pad_to_16_crop_back_and_never_resize_or_mutate(artifacts, shape):
    image = np.linspace(0, .5, np.prod(shape), dtype=np.float32).reshape(shape)
    before = image.copy()
    factory = FakeFactory()
    model = load(artifacts, factory)
    prepared = model.prepare(image)
    assert model.session_loaded is True
    endpoint = prepared.endpoint
    np.testing.assert_allclose(endpoint, image + .2, atol=1e-7)
    np.testing.assert_array_equal(image, before)
    tensor = factory.calls[0][1]['input']
    h, w, _ = shape
    assert tensor.shape == (1, 3, (h + 15)//16*16, (w + 15)//16*16)
    assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
    np.testing.assert_array_equal(tensor[0, :, :h, :w].transpose(1, 2, 0), image)
    np.testing.assert_allclose(tensor[0, :, -1, -1], image[-1, -1])
    assert factory.created == [(str(artifacts.model), ['CPUExecutionProvider'])]


def test_endpoint_is_clipped_before_partial_blend(artifacts):
    image = np.array([[[.9, .1, .4]]], dtype=np.float32)

    def prediction(tensor):
        out = np.empty_like(tensor)
        out[:, 0] = 2.0
        out[:, 1] = -1.0
        out[:, 2] = .8
        return out

    factory = FakeFactory(prediction)
    model = load(artifacts, factory)
    prepared = model.prepare(image)
    np.testing.assert_allclose(prepared.endpoint, [[[1, 0, .8]]], atol=1e-7)
    np.testing.assert_allclose(prepared.at(50), [[[.95, .05, .6]]], atol=1e-7)
    # If clipping occurred after interpolation, the first two channels would be 1 and 0.
    wrong = np.clip(image + (np.array([[[2, -1, .8]]]) - image) * .5, 0, 1)
    assert not np.allclose(prepared.at(50), wrong)
    assert len(factory.calls) == 1


def test_prepared_slider_cache_owns_source_and_endpoint(artifacts):
    factory = FakeFactory()
    prepared = load(artifacts, factory).prepare(np.full((19, 23, 3), .3, np.float32))
    original = prepared.source
    endpoint = prepared.endpoint
    for degree in (0, 25, 50, 75, 100, 25.5):
        np.testing.assert_allclose(prepared.at(degree), original + (endpoint - original) * (degree / 100), atol=1e-7)
    prepared.source[:] = 0
    prepared.endpoint[:] = 0
    prepared.at(100)[:] = 0
    np.testing.assert_allclose(prepared.at(50), .4, atol=1e-7)
    assert len(factory.calls) == 1


def test_mutating_input_after_prepare_does_not_change_cache(artifacts):
    image = np.full((7, 8, 3), .25, np.float32)
    prepared = load(artifacts).prepare(image)
    image[:] = 1
    np.testing.assert_allclose(prepared.at(0), .25)
    np.testing.assert_allclose(prepared.at(100), .45)


def test_no_extra_mask_parameter_or_reapplication(artifacts):
    image = np.full((16, 16, 3), .2, np.float32)
    model = load(artifacts, FakeFactory(lambda x: np.full_like(x, .8)))
    np.testing.assert_allclose(model.process(image, 50), .5, atol=1e-7)
    with pytest.raises(TypeError):
        model.process(image, 50, mask=np.zeros((16, 16, 1)))


@pytest.mark.parametrize('degree', [-1, 101, float('nan'), float('inf'), -float('inf'), True,
                                   np.bool_(False), '50', None, np.array([50])])
def test_invalid_degree_rejected_without_loading_session(artifacts, degree):
    factory = FakeFactory()
    model = load(artifacts, factory)
    image = np.zeros((3, 7, 3), dtype=np.float32)
    with pytest.raises(ValueError, match='degree'):
        model.process(image, degree)
    with pytest.raises(ValueError, match='degree'):
        PreparedEndpoint(image, image, preset='textured').at(degree)
    assert not factory.created


@pytest.mark.parametrize('image', [None, [[.2, .3, .4]], np.zeros((3, 4), np.float32),
                                   np.zeros((1, 3, 4, 5), np.float32), np.zeros((2, 3, 4), np.float32),
                                   np.empty((0, 4, 3), np.float32), np.empty((3, 0, 3), np.float32),
                                   np.zeros((3, 4, 3), np.uint8), np.ones((3, 4, 3), np.float32)*1.01,
                                   np.ones((3, 4, 3), np.float32)*-.01,
                                   np.full((3, 4, 3), np.nan, np.float32),
                                   np.full((3, 4, 3), np.inf, np.float32)])
def test_invalid_image_rejected_also_at_degree_zero(artifacts, image):
    factory = FakeFactory()
    model = load(artifacts, factory)
    for degree in (0, 100):
        with pytest.raises(ValueError):
            model.process(image, degree)
    assert not factory.created


@pytest.mark.parametrize('preset', ['textured', 'neutral_gray'])
def test_accepts_actual_export_schema_for_both_presets(tmp_path, preset):
    artifact = make_artifacts(tmp_path / preset, preset=preset)
    model = load(artifact)
    assert model.report['preset'] == preset
    report = model.report
    report['preset'] = 'mutated'
    assert model.report['preset'] == preset


@pytest.mark.parametrize('change,match', [
    (lambda r: r.update(status='failed'), 'status=passed'),
    (lambda r: r.update(schema_version=0), 'schema_version'),
    (lambda r: r.update(preset='neutral_gray'), 'preset'),
    (lambda r: r.update(onnx_sha256='0'*64), 'SHA-256'),
    (lambda r: r.update(onnx_bytes=1), 'byte size'),
    (lambda r: r.update(teacher_signature='0'*64), 'signature'),
    (lambda r: r.update(epoch=0), 'epoch'),
    (lambda r: r['tensor_contract'].update(output='raw control map'), 'tensor contract'),
    (lambda r: r['tensor_contract'].update(recommended_spatial_multiple=8), 'multiple 16'),
    (lambda r: r['tensor_contract'].update(dynamic_axes=['batch']), 'dynamic spatial'),
    (lambda r: r['numerical_validation']['probes'][0].update(max_abs=.5), 'probe'),
    (lambda r: r.update(contract_sha256='0'*64), 'split contract'),
])
def test_invalid_export_reports_fail_closed(artifacts, change, match):
    change(artifacts.report)
    write_json(artifacts.report_path, artifacts.report)
    with pytest.raises(ValueError, match=match):
        load(artifacts)


@pytest.mark.parametrize('strength', [0, 60, 70, 99, 101, True])
def test_teacher_selected_parameter_must_be_exactly_100(tmp_path, strength):
    artifacts = make_artifacts(tmp_path, strength=strength)
    with pytest.raises(ValueError, match='degree 100'):
        load(artifacts)


def test_rejects_mixed_effect_teacher_even_if_all_hashes_match(artifacts):
    artifacts.payload['params']['neutral_gray'] = 50
    rewrite_teacher(artifacts)
    with pytest.raises(ValueError, match='only the selected'):
        load(artifacts)


def test_rejects_legacy_amplified_teacher(artifacts):
    artifacts.payload['params']['blend_mode'] = 'legacy_diagnostic'
    rewrite_teacher(artifacts)
    with pytest.raises(ValueError, match='opaque LinearLight'):
        load(artifacts)


def test_missing_changed_teacher_manifest_or_preset_rejected(artifacts):
    artifacts.manifest.write_text('{}')
    with pytest.raises(ValueError, match='teacher manifest'):
        load(artifacts)


def test_teacher_signature_cannot_be_replaced_without_payload_rehash(artifacts):
    artifacts.payload['params']['textured_smooth'] = 70
    write_json(artifacts.manifest, dict(schema=2, teachers={'textured': artifacts.entry}))
    identity = dict(manifest=str(artifacts.manifest), sha256=file_sha(artifacts.manifest))
    artifacts.report['teacher'] = identity
    artifacts.report['split_contract']['teacher'] = identity
    artifacts.report['contract_sha256'] = canonical_sha(artifacts.report['split_contract'])
    write_json(artifacts.report_path, artifacts.report)
    with pytest.raises(ValueError, match='signature'):
        load(artifacts)


def test_identical_relocated_manifest_override_is_supported(artifacts, tmp_path):
    moved = tmp_path / 'relocated_manifest.json'
    moved.write_bytes(artifacts.manifest.read_bytes())
    artifacts.report['teacher']['manifest'] = '/missing/original/teacher.json'
    artifacts.report['split_contract']['teacher'] = artifacts.report['teacher'].copy()
    artifacts.report['contract_sha256'] = canonical_sha(artifacts.report['split_contract'])
    write_json(artifacts.report_path, artifacts.report)
    model = load(artifacts, teacher_manifest_path=moved)
    assert model.preset == 'textured'


def test_model_tampering_after_constructor_rejected_before_session(artifacts):
    factory = FakeFactory()
    model = load(artifacts, factory)
    artifacts.model.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='SHA-256 changed'):
        model.prepare(np.zeros((1, 1, 3), np.float32))
    assert not factory.created


@pytest.mark.parametrize('prediction', [
    lambda x: np.full_like(x, np.nan),
    lambda x: x[:, :, :-1, :],
    lambda x: x.astype(np.float64),
])
def test_invalid_model_output_rejected(artifacts, prediction):
    model = load(artifacts, FakeFactory(prediction))
    with pytest.raises(ValueError, match='student output'):
        model.prepare(np.zeros((17, 19, 3), np.float32))


def test_session_tensor_contract_is_checked(artifacts):
    factory = FakeFactory()
    factory.input.shape = [1, 3, 512, 512]
    with pytest.raises(ValueError, match='dynamic spatial'):
        load(artifacts, factory).prepare(np.zeros((17, 19, 3), np.float32))


def test_unsupported_preset_rejected(artifacts):
    with pytest.raises(ValueError, match='preset'):
        StudentEndpointModel(artifacts.model, preset='unknown', session_factory=FakeFactory())


def test_validated_blemish_endpoint_uses_cached_full_strength_and_external_degree(tmp_path):
    artifacts = make_artifacts(tmp_path, preset='blemish')
    factory = FakeFactory(lambda x: np.full_like(x, 1.4))
    model = load(artifacts, factory)
    source = np.full((17, 23, 3), .2, np.float32)
    np.testing.assert_array_equal(model.process(source, 0), source)
    assert not factory.created
    prepared = model.prepare(source)
    np.testing.assert_array_equal(prepared.at(100), np.ones_like(source))
    np.testing.assert_allclose(prepared.at(50), .6, atol=1e-7)
    np.testing.assert_allclose(prepared.at(25), .4, atol=1e-7)
    assert len(factory.calls) == 1
    assert model.report['preset'] == 'blemish'


@pytest.mark.parametrize('change,match', [
    (lambda p: p.pop('teacher_validation'), 'validated research attestation'),
    (lambda p: p.update(teacher_validation=None), 'validated research attestation'),
    (lambda p: p['teacher_validation'].update(validated=False), 'validated research attestation'),
    (lambda p: p['teacher_validation'].update(validated='true'), 'validated research attestation'),
    (lambda p: p['teacher_validation'].update(degree=80), 'degree must be 100'),
    (lambda p: p['teacher_validation'].update(degree=True), 'degree must be 100'),
    (lambda p: p['teacher_validation'].update(preset='textured'), 'preset mismatch'),
    (lambda p: p['teacher_validation'].update(scope=''), 'review scope'),
    (lambda p: p['teacher_validation'].pop('teacher_signatures'), 'base teacher signature'),
    (lambda p: p['teacher_validation'].update(teacher_signatures={'textured': '1'*64}), 'base teacher signature'),
    (lambda p: p['teacher_validation'].update(teacher_signatures={'blemish': '1'*64}), 'base teacher signature'),
    (lambda p: p['params'].update(feather=11), 'base teacher signature'),
    (lambda p: p['teacher_validation'].update(evidence=[]), 'nonempty evidence'),
    (lambda p: p['teacher_validation'].update(evidence='reviewed'), 'nonempty evidence'),
    (lambda p: p['teacher_validation'].update(evidence=['review.json']), 'path and SHA-256'),
    (lambda p: p['teacher_validation']['evidence'][0].pop('sha256'), 'path and SHA-256'),
    (lambda p: p['teacher_validation']['evidence'][0].update(sha256='1'*64), 'evidence is missing'),
    (lambda p: p['teacher_validation']['evidence'][0].update(path='/missing/research-review.json'), 'evidence is missing'),
    (lambda p: p['models'].pop('lama_inpaint'), 'model hashes'),
    (lambda p: p['models'].update(blemish='invalid'), 'model hashes'),
    (lambda p: p.pop('source_sha256'), 'source hashes'),
])
def test_invalid_blemish_attestation_rejected_even_with_self_consistent_export(tmp_path, change, match):
    artifacts = make_artifacts(tmp_path, preset='blemish')
    change(artifacts.payload)
    rewrite_teacher(artifacts)
    with pytest.raises(ValueError, match=match):
        load(artifacts)


def test_blemish_base_signature_must_use_unattested_payload_not_final_payload(tmp_path):
    artifacts = make_artifacts(tmp_path, preset='blemish')
    validation = artifacts.payload['teacher_validation']
    validation['teacher_signatures']['blemish'] = artifacts.entry['signature']
    rewrite_teacher(artifacts)
    with pytest.raises(ValueError, match='base teacher signature'):
        load(artifacts)


def test_blemish_evidence_file_mutation_invalidates_attestation(tmp_path):
    artifacts = make_artifacts(tmp_path, preset='blemish')
    evidence = Path(artifacts.payload['teacher_validation']['evidence'][0]['path'])
    evidence.write_text('changed review content')
    with pytest.raises(ValueError, match='evidence is missing or its SHA-256 changed'):
        load(artifacts)


@pytest.mark.parametrize('strength', [0, 60, 80, 99, 101, True])
def test_blemish_teacher_must_be_degree100(tmp_path, strength):
    artifacts = make_artifacts(tmp_path, preset='blemish', strength=strength)
    with pytest.raises(ValueError, match='degree 100'):
        load(artifacts)


@pytest.mark.parametrize('other', ['neutral_gray', 'textured_smooth', 'qxc', 'hand_neutral_gray', 'uniform_skin_tone'])
def test_blemish_teacher_rejects_other_effects(tmp_path, other):
    artifacts = make_artifacts(tmp_path, preset='blemish')
    artifacts.payload['params'][other] = 1
    artifacts.payload['teacher_validation']['teacher_signatures']['blemish'] = canonical_sha(
        dict(artifacts.payload, teacher_validation=None))
    rewrite_teacher(artifacts)
    with pytest.raises(ValueError, match='only the selected'):
        load(artifacts)


def test_blemish_payload_preset_mismatch_rejected(tmp_path):
    artifacts = make_artifacts(tmp_path, preset='blemish')
    artifacts.payload['preset'] = 'textured'
    rewrite_teacher(artifacts)
    with pytest.raises(ValueError, match='no matching preset'):
        load(artifacts)


def test_report_nonfinite_json_rejected(artifacts):
    artifacts.report['numerical_validation']['max_abs_tolerance'] = float('nan')
    write_json(artifacts.report_path, artifacts.report)
    with pytest.raises(ValueError, match='nonfinite JSON'):
        load(artifacts)



def make_feature_artifacts(folder, monkeypatch, preset):
    import turing_sdk.student as student
    a = make_artifacts(folder)
    policy = student._FEATURE_POLICIES[preset]
    params = {name: 100 for name in policy['degree_fields']}
    if preset == 'body_neutral_gray':
        params = dict(a.payload['params'], textured_smooth=0, neutral_gray=100)
    a.payload.update(preset=preset, params=params, size=policy['size'],
                     models={name: '7'*64 for name in policy['models']})
    paths = {}
    for name in policy['sources'] | policy['optional_sources']:
        path = folder / (name + '.fixture')
        path.write_text('immutable fixture ' + name)
        paths[name] = path
    monkeypatch.setattr(student, '_SOURCE_PATHS', paths)
    a.payload['source_sha256'] = {name: file_sha(path) for name, path in paths.items()}
    if preset == 'body_skin_unify':
        a.payload['params']['twice_alpha'] = 1
        a.payload.update(channel_order='RGBengineering', generator_sha256='8'*64,
                         source_pairs_manifest_sha256='9'*64,
                         mask_adaptation='SKIN_FULL SDK32 body/full intersector stored mask fixture',
                         mathematics='two native LUT stages; fixture native endpoint')
    a.report['preset'] = preset
    split = a.report['split_contract']
    split.update(preset=preset, source_groups={'ffhq--00001':'source1','ffhq--00002':'source2'})
    split['source_groups_sha256'] = canonical_sha(split['source_groups'])
    rewrite_teacher(a)
    return a


@pytest.mark.parametrize('preset', ['face_skin_unify','body_neutral_gray','eye_hxs','flw','body_skin_unify'])
def test_new_fixed_feature_policy_accepts_fixture(tmp_path, monkeypatch, preset):
    a=make_feature_artifacts(tmp_path,monkeypatch,preset)
    model=load(a)
    assert model.preset == preset and not model.session_loaded


@pytest.mark.parametrize('preset', ['face_skin_unify','body_neutral_gray','eye_hxs','flw','body_skin_unify'])
@pytest.mark.parametrize('failure', ['source_missing','source_extra','model_missing','degree','size','other_effect'])
def test_new_feature_policy_rejects_tampered_core(tmp_path,monkeypatch,preset,failure):
    import turing_sdk.student as student
    a=make_feature_artifacts(tmp_path,monkeypatch,preset)
    policy=student._FEATURE_POLICIES[preset]
    if failure=='source_missing':a.payload['source_sha256'].pop(next(iter(policy['sources'])))
    if failure=='source_extra':a.payload['source_sha256']['unknown']='8'*64
    if failure=='model_missing':a.payload['models'].pop(next(iter(policy['models'])))
    if failure=='degree':a.payload['params'][next(iter(policy['degree_fields']))]=99
    if failure=='size':a.payload['size']=128
    if failure=='other_effect':a.payload['params']['blemish']=1
    rewrite_teacher(a)
    with pytest.raises(ValueError):load(a)


@pytest.mark.parametrize('failure',['missing','bad_sha','coverage','leakage'])
def test_source_groups_require_exact_coverage_and_disjoint_sources(tmp_path,monkeypatch,failure):
    a=make_feature_artifacts(tmp_path,monkeypatch,'eye_hxs')
    split=a.report['split_contract']
    if failure=='missing':
        split.pop('source_groups');split.pop('source_groups_sha256')
    elif failure=='bad_sha':split['source_groups_sha256']='0'*64
    elif failure=='coverage':
        split['source_groups']['extra-eye']='source3'
        split['source_groups_sha256']=canonical_sha(split['source_groups'])
    else:
        split['source_groups']['ffhq--00002']='source1'
        split['source_groups_sha256']=canonical_sha(split['source_groups'])
    rewrite_teacher(a)
    with pytest.raises(ValueError,match='source group'):load(a)


@pytest.mark.parametrize('when',['constructor','before_session'])
def test_feature_source_file_sha_checked_without_importing_teacher(tmp_path,monkeypatch,when):
    import turing_sdk.student as student
    a=make_feature_artifacts(tmp_path,monkeypatch,'flw')
    factory=FakeFactory()
    if when=='before_session':model=load(a,factory)
    student._SOURCE_PATHS['flw'].write_text('changed source')
    with pytest.raises(ValueError,match='source file missing/changed'):
        if when=='constructor':load(a,factory)
        else:model.prepare(np.zeros((17,19,3),np.float32))
    assert not factory.created


def test_body_requires_mask_only_for_positive_calls_and_never_plain_lerp(tmp_path,monkeypatch):
    a=make_feature_artifacts(tmp_path,monkeypatch,'body_neutral_gray')
    factory=FakeFactory(lambda x:np.ones_like(x)*1.4)
    model=load(a,factory)
    src=np.full((1,4,3),.2,np.float32)
    np.testing.assert_array_equal(model.process(src,0),src)
    assert not factory.created
    with pytest.raises(ValueError,match='explicit combined'):model.process(src,100)
    assert not factory.created
    mask=np.array([[[0],[.25],[.5],[1]]],np.float32)
    prepared=model.prepare(src,mask=mask)
    expected=np.array([[[.2]*3,[.6]*3,[.6]*3,[1.]*3]],np.float32)
    np.testing.assert_allclose(prepared.at(50),expected,atol=1e-7)
    np.testing.assert_array_equal(prepared.at(0),src)
    np.testing.assert_allclose(prepared.at(100)[0,0],src[0,0])
    assert not np.allclose(prepared.at(50),src+(prepared.endpoint-src)*.5)
    mask[:]=0;prepared.blend_mask[:]=0
    np.testing.assert_allclose(prepared.at(50),expected,atol=1e-7)
    assert len(factory.calls)==1


@pytest.mark.parametrize('mask',[None,np.zeros((2,3)),np.full((1,4,1),np.nan),np.ones((1,4,1))*1.1])
def test_body_invalid_mask_rejected_before_network(tmp_path,monkeypatch,mask):
    a=make_feature_artifacts(tmp_path,monkeypatch,'body_neutral_gray');factory=FakeFactory();model=load(a,factory)
    with pytest.raises(ValueError):model.prepare(np.full((1,4,3),.4,np.float32),mask=mask)
    assert not factory.created


@pytest.mark.parametrize('preset', ['eye_hxs', 'flw', 'face_skin_unify'])
def test_linear_feature_explicit_hard_protection_never_squares_soft_allowance(tmp_path,monkeypatch,preset):
    a=make_feature_artifacts(tmp_path,monkeypatch,preset)
    factory=FakeFactory(lambda x:np.full_like(x,.8));model=load(a,factory)
    src=np.full((1,4,3),.2,np.float32)
    allow=np.array([[[0],[.25],[1],[1]]],np.float32)
    iris=np.array([[[0],[0],[1],[0]]],np.float32)
    prepared=model.prepare_masked(src,allow,preserved_mask=iris)
    assert type(prepared) is PreparedEndpoint and prepared.preset == preset
    np.testing.assert_array_equal(prepared.at(0), src)
    np.testing.assert_allclose(prepared.at(100),[[[.2]*3,[.8]*3,[.2]*3,[.8]*3]],atol=1e-7)
    np.testing.assert_allclose(prepared.at(50),[[[.2]*3,[.5]*3,[.2]*3,[.5]*3]],atol=1e-7)
    assert len(factory.calls)==1


def test_new_feature_support_does_not_relax_legacy_other_effect_params(artifacts):
    artifacts.payload['params'].pop('qxc')
    rewrite_teacher(artifacts)
    with pytest.raises(ValueError,match='only the selected'):load(artifacts)



def test_body_skin_unify_is_linear_endpoint_not_body_neutral_ratio(tmp_path,monkeypatch):
    from turing_sdk.student import PreparedBodyEndpoint
    a=make_feature_artifacts(tmp_path,monkeypatch,'body_skin_unify')
    factory=FakeFactory(lambda x:np.ones_like(x)*1.4);model=load(a,factory)
    src=np.full((1,4,3),.2,np.float32)
    np.testing.assert_array_equal(model.process(src,0),src)
    assert not factory.created
    with pytest.raises(ValueError,match='explicit combined'):model.process(src,100)
    assert not factory.created
    mask=np.array([[[0],[.25],[.5],[1]]],np.float32)
    prepared=model.prepare(src,mask=mask)
    assert type(prepared) is PreparedEndpoint and not isinstance(prepared,PreparedBodyEndpoint)
    np.testing.assert_allclose(prepared.at(100),[[[.2]*3,[1.]*3,[1.]*3,[1.]*3]],atol=1e-7)
    # The baked endpoint must not be attenuated by soft mask a second time,
    # and degree50 at mask1 is .6 rather than body-neutral's saturated 1.0.
    np.testing.assert_allclose(prepared.at(50),[[[.2]*3,[.6]*3,[.6]*3,[.6]*3]],atol=1e-7)
    mask[:]=0
    np.testing.assert_allclose(prepared.at(25),[[[.2]*3,[.4]*3,[.4]*3,[.4]*3]],atol=1e-7)
    assert len(factory.calls)==1


@pytest.mark.parametrize('change,match',[
    (lambda p:p['params'].update(body_skin_unify=101),'degree 100'),
    (lambda p:p['params'].update(degree=101),'degree 100'),
    (lambda p:p['params'].update(twice_alpha=2),'twice_alpha=1'),
    (lambda p:p['params'].update(twice_alpha=True),'twice_alpha=1'),
    (lambda p:p['params'].pop('twice_alpha'),'twice_alpha=1'),
    (lambda p:p['models'].update(body_color='1'*64),'must not substitute'),
    (lambda p:p['models'].update(body_color_101='1'*64),'must not substitute'),
    (lambda p:p.update(channel_order='BGR'),'RGBengineering'),
    (lambda p:p.pop('generator_sha256'),'provenance hashes'),
    (lambda p:p.update(source_pairs_manifest_sha256='bad'),'provenance hashes'),
    (lambda p:p.update(mathematics='single image enhancement'),'two native LUT stages'),
    (lambda p:p.update(mask_adaptation='SKIN_FULL SDK32 soft'),'stored mask'),
])
def test_native_body_skin_unify_specific_policy_rejects(tmp_path,monkeypatch,change,match):
    a=make_feature_artifacts(tmp_path,monkeypatch,'body_skin_unify')
    change(a.payload);rewrite_teacher(a)
    with pytest.raises(ValueError,match=match):load(a)


@pytest.mark.parametrize('mask',[None,np.zeros((2,3)),np.full((1,4,1),np.nan),np.ones((1,4,1))*1.1])
def test_body_skin_unify_positive_requires_valid_mask(tmp_path,monkeypatch,mask):
    a=make_feature_artifacts(tmp_path,monkeypatch,'body_skin_unify');factory=FakeFactory();model=load(a,factory)
    source=np.full((1,4,3),.2,np.float32)
    with pytest.raises(ValueError):model.process(source,50,mask=mask)
    assert not factory.created


@pytest.mark.parametrize('failure',['missing','coverage','leakage'])
def test_body_skin_unify_groups_remain_strict(tmp_path,monkeypatch,failure):
    a=make_feature_artifacts(tmp_path,monkeypatch,'body_skin_unify');split=a.report['split_contract']
    if failure=='missing':
        split.pop('source_groups');split.pop('source_groups_sha256')
    else:
        if failure=='coverage':split['source_groups']['extra']='source3'
        else:split['source_groups']['ffhq--00002']='source1'
        split['source_groups_sha256']=canonical_sha(split['source_groups'])
    rewrite_teacher(a)
    with pytest.raises(ValueError,match='source group'):load(a)


def test_body_skin_unify_runtime_source_file_is_immutable(tmp_path,monkeypatch):
    import turing_sdk.student as student
    a=make_feature_artifacts(tmp_path,monkeypatch,'body_skin_unify');factory=FakeFactory();model=load(a,factory)
    student._SOURCE_PATHS['body_tone'].write_text('changed')
    with pytest.raises(ValueError,match='source file missing/changed'):
        model.prepare(np.zeros((1,4,3),np.float32),mask=np.ones((1,4,1),np.float32))
    assert not factory.created



@pytest.mark.parametrize('preset',['flw','face_skin_unify'])
def test_linear_feature_default_prepare_unchanged_and_masked_output_clips_first(tmp_path,monkeypatch,preset):
    a=make_feature_artifacts(tmp_path,monkeypatch,preset)
    factory=FakeFactory(lambda x:np.full_like(x,1.4));model=load(a,factory)
    src=np.full((1,3,3),.2,np.float32)
    raw=model.prepare(src)
    np.testing.assert_array_equal(raw.at(100),np.ones_like(src))
    allow=np.array([[[0],[.2],[1]]],np.float32)
    prepared=model.prepare_masked(src,allow)
    np.testing.assert_array_equal(prepared.at(100)[0,0],src[0,0])
    np.testing.assert_allclose(prepared.at(50),[[[.2]*3,[.6]*3,[.6]*3]],atol=1e-7)
    assert len(factory.calls)==2


@pytest.mark.parametrize('preset',['body_neutral_gray','body_skin_unify','textured','neutral_gray','blemish'])
def test_prepare_masked_rejects_non_linear_region_roles_before_inference(tmp_path,monkeypatch,preset):
    a=(make_feature_artifacts(tmp_path,monkeypatch,preset) if preset.startswith('body_')
       else make_artifacts(tmp_path,preset=preset))
    factory=FakeFactory();model=load(a,factory)
    src=np.zeros((1,3,3),np.float32)
    with pytest.raises(ValueError,match='only for eye_hxs, flw or face_skin_unify'):
        model.prepare_masked(src,np.ones((1,3,1),np.float32))
    assert not factory.created
