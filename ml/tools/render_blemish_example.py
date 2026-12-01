#!/usr/bin/env python3
"""Render the user's PixelMaster example against a qualified degree100 blemish student.

Read-only source; outputs go to a new comparison directory. Models, evidence and
teacher sources are identity-checked before use. This is an illustrative ordinary
RGB example; no original GUI/RAW color-domain parity is claimed.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import hashlib

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from turing_sdk.student import StudentEndpointModel
from turing_sdk.retouch import TuringRetoucher, Params
from turing_sdk.runtime import imread_rgb


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_rgb(path, rgb):
    pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    if not cv2.imwrite(str(path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
        raise RuntimeError('Could not write comparison image')


def stats(a, b):
    delta = np.abs(a - b)
    return dict(mae_u8=float(delta.mean() * 255), p99_abs_u8=float(np.quantile(delta, .99) * 255),
                max_abs_u8=float(delta.max() * 255))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent / 'example-arw/example-small.png')
    parser.add_argument('--model', type=Path, default=ROOT/'exports/blemish-v6-strength100-effectcrop128-3080.onnx')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--provider', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError('Comparison directory must be empty; previous artifacts are preserved')
    providers = ['CPUExecutionProvider']
    if args.provider == 'cuda':
        import os
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
            raise ValueError('CUDA example expects explicitly selected physical GPU1')
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CUDA provider unavailable')
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.log_severity_level = 3
    def factory(path, providers):
        chosen = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if args.provider == 'cuda' else ['CPUExecutionProvider']
        return ort.InferenceSession(path, so, providers=chosen)
    student = StudentEndpointModel(args.model, preset='blemish', session_factory=factory)
    manifest_path = Path(student.report['teacher']['manifest'])
    payload = json.loads(manifest_path.read_text())['teachers']['blemish']['contract']
    for name, expected in payload['source_sha256'].items():
        if sha(ROOT/'turing_sdk'/(name+'.py')) != expected:
            raise ValueError('Teacher implementation changed: ' + name)
    from turing_sdk.models import get
    for key, expected in payload['models'].items():
        if sha(get(key).path) != expected:
            raise ValueError('Teacher model changed: ' + key)
    rgb = imread_rgb(args.source); image = rgb.astype(np.float32) / 255
    assert np.array_equal(student.process(image, 0), image) and not student.session_loaded
    started = time.perf_counter(); cache = student.prepare(image)
    endpoint = cache.at(100); student_seconds = time.perf_counter() - started
    teacher = TuringRetoucher(threads=2, provider=providers[0])
    started = time.perf_counter(); target = teacher.process(image, Params(**payload['params']))
    teacher_seconds = time.perf_counter() - started
    if endpoint.shape != image.shape or target.shape != image.shape or not np.isfinite(target).all():
        raise ValueError('Example output shape/finiteness mismatch')
    for name, img in [('source', image), ('teacher100', target), ('student100', endpoint), ('student50', cache.at(50))]:
        save_rgb(args.out/(name+'.png'), img)
    save_rgb(args.out/'error_x16.png', np.clip(np.abs(endpoint-target)*16, 0, 1))
    box = (374, 435, 611, 676)
    if image.shape[0] != 1740 or image.shape[1] != 1152:
        raise ValueError('Fixed display crop is qualified for the named 1152x1740 example only')
    x0,y0,x1,y1 = box
    images, labels = [image, target, endpoint], ['原图', '教师 · 祛斑100', '学生 · 祛斑100']
    font = ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc', 24)
    for cropped, width, name in [(True, 474, 'face.png'), (False, 450, 'full.jpg')]:
        panels = []
        for img, label in zip(images, labels):
            if cropped: img = img[y0:y1, x0:x1]
            im = Image.fromarray(np.rint(np.clip(img,0,1)*255).astype(np.uint8))
            im = im.resize((width, round(im.height*width/im.width)), Image.Resampling.LANCZOS)
            panel = Image.new('RGB', (width,im.height+58), (20,24,30)); panel.paste(im,(0,58))
            ImageDraw.Draw(panel).text((12,12),label,font=font,fill=(242,245,250)); panels.append(panel)
        grid = Image.new('RGB',(width*3,panels[0].height))
        for j,panel in enumerate(panels):grid.paste(panel,(j*width,0))
        if name.endswith('.jpg'):grid.save(args.out/name,quality=96,subsampling=0)
        else:grid.save(args.out/name)
    report = dict(source=str(args.source.resolve()),source_sha256=sha(args.source), model=str(args.model.resolve()),
                  model_sha256=sha(args.model),degree=100,provider=providers[0],shape=list(image.shape),
                  scope='original1152x1740 ordinary RGB full-frame/pad16; teacher ROI/masks adapted, no original GUI parity',
                  degree0_exact_identity_no_session=True,student_seconds=student_seconds,teacher_seconds=teacher_seconds,
                  full_student_teacher=stats(endpoint,target),face_student_teacher=stats(endpoint[y0:y1,x0:x1],target[y0:y1,x0:x1]),
                  face_teacher_source=stats(target[y0:y1,x0:x1],image[y0:y1,x0:x1]),
                  face_student_source=stats(endpoint[y0:y1,x0:x1],image[y0:y1,x0:x1]),face_crop_xyxy=list(box))
    (args.out/'render_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
