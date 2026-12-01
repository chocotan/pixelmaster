"""Reference fixture for feature_tests.rs; no training files are modified.

Exercise the real Python prepare/at consumers and installed CPU ORT. Immutable
model/report/teacher hashes replace replaying thousands of training pair commits.
Only that redundant provenance replay is bypassed; inference and postprocessing
remain the original consumer implementations.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

root, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(root))
from turing_sdk.student import StudentEndpointModel
from turing_sdk import masked_body_student as body
from turing_sdk import masked_face_student as face
from turing_sdk import masked_hlsmooth_student as smooth


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned_report(model_path, report_path=None, *args):
    model_path = Path(model_path)
    entry = entries[model_path.resolve()]
    report_path = Path(report_path) if report_path else Path(str(model_path) + '.export.json')
    assert sha(model_path) == entry['model_sha256']
    assert sha(report_path) == entry['export_report']['sha256']
    report = json.loads(report_path.read_text())
    contract = report.get('contract', report.get('split_contract'))
    teacher = contract['teacher']
    assert sha(teacher['manifest']) == teacher['sha256']
    manifest = json.loads(Path(teacher['manifest']).read_text())
    signature = manifest['teachers'][entry['preset']]['signature']
    assert signature == contract.get('teacher_signature', report.get('teacher_signature'))
    return report


index = json.loads((root/'exports/feature-students-strength100-index.json').read_text())
entries = {(root/e['model']).resolve(): e for e in index['models']}
body.verify_masked_report = pinned_report
face.verify_masked_face_report = pinned_report
smooth.verify_masked_hlsmooth_report = pinned_report

height, width = 33, 19
source = (((np.arange(height*width*3)*37 + 11) % 251).astype(np.float32)/np.float32(250)).reshape(height, width, 3)
mask = np.array([0, 0.001, 0.1, 0.25, 0.5, 0.75, 1], np.float32)[np.arange(height*width) % 7].reshape(height, width, 1)
preserved = np.zeros((height, width, 1), np.float32)
preserved.reshape(-1)[np.arange(height*width) % 11 == 0] = np.float32(0.01)
zero = np.zeros_like(mask)
output.mkdir(parents=True, exist_ok=True)
for name, array in [('source', source), ('mask', mask), ('preserved', preserved)]:
    array.astype('<f4').tofile(output/(name+'.f32'))

results = {}
for entry in index['models']:
    preset = entry['preset']
    model_path = root/entry['model']
    pinned_report(model_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(model_path), opts, providers=['CPUExecutionProvider'])
    factory = lambda *args, **kwargs: session
    if preset in ('face_skin_unify', 'eye_hxs'):
        model = StudentEndpointModel(model_path, preset=preset, session_factory=factory)
        cache = model.prepare_masked(source, mask, preserved_mask=preserved)
        zero_cache = model.prepare_masked(source, zero)
    elif preset == 'body_neutral_gray':
        model = body.MaskedBodyStudent(model_path, session_factory=factory)
        cache = model.prepare(source, mask)
        zero_cache = model.prepare(source, zero)
    elif preset == 'flw':
        model = face.MaskedFaceStudent(model_path, session_factory=factory)
        cache = model.prepare(source, mask)
        zero_cache = model.prepare(source, zero)
    elif preset == 'body_hlsmooth':
        model = smooth.MaskedHLSmoothStudent(model_path, session_factory=factory, allow_unqualified_sizes=True)
        cache = model.prepare(source, mask)
        zero_cache = model.prepare(source, zero)
    else:
        raise AssertionError(preset)
    if entry['input_channels'] == 4:
        # Optional extra hard protection exposed by the Rust common API. This is
        # independent of condition masks and retains the Python body's own ratio.
        endpoint = cache.endpoint100 if preset == 'body_neutral_gray' else cache._endpoint
        endpoint.setflags(write=True)
        endpoint[preserved[..., 0] > 0] = source[preserved[..., 0] > 0]
        endpoint.setflags(write=False)
    degree_sha256 = {}
    for degree in range(101):
        actual = cache.at(degree)
        assert np.array_equal(actual[(mask[..., 0] == 0) | (preserved[..., 0] > 0)], source[(mask[..., 0] == 0) | (preserved[..., 0] > 0)])
        assert np.array_equal(zero_cache.at(degree), source)
        path = output/f'{preset}-{degree}.f32'
        actual.astype('<f4').tofile(path)
        degree_sha256[str(degree)] = sha(path)
    results[preset] = dict(model_sha256=sha(model_path), report_sha256=sha(str(model_path)+'.export.json'),
                           degree_sha256=degree_sha256, provider=session.get_providers(),
                           zero_mask_exact=True, protected_pixels_exact=True)
(output/'reference.json').write_text(json.dumps(dict(width=width, height=height, ort_version=ort.__version__, models=results), indent=2))
print(f'Python ORT {ort.__version__}: five models, 505 degree probes, exact zero/protection; {output}')
