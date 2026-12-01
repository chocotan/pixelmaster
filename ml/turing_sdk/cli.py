"""Command-line interface: `python -m turing_sdk.cli <cmd> ...` or the `turing-retouch` console script.

Commands
  info                      list models and their provenance
  retouch  --in IMG --out IMG [--preset NAME | --blemish 60 --textured 60 ...]
  batch    --in DIR --out DIR [--glob '*.jpg'] [--preset NAME] [--recursive]
  grid     --in IMG --out GRID.jpg          render a before/after grid of several presets
  mask     --in IMG --out MASK.png --region face|full
  export-pairs --in DIR --out DIR --preset NAME   write (input, target) training pairs + manifest
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .models import ALL
from .retouch import Params, TuringRetoucher

PRESETS = {
    # name            blemish textured neutral_gray uniform  hand_ng   protect
    'none':           dict(),
    'natural':        dict(blemish=60, textured_smooth=40, neutral_gray=30),
    'standard':       dict(blemish=70, textured_smooth=60, neutral_gray=45),
    'strong':         dict(blemish=85, textured_smooth=80, neutral_gray=65, uniform_skin_tone=30),
    'neutral_gray':   dict(neutral_gray=60),
    'textured':       dict(textured_smooth=70),
    'blemish':        dict(blemish=80),
    'hand':           dict(hand_neutral_gray=60),
}


def _params_from_args(a: argparse.Namespace) -> Params:
    p = Params()
    if getattr(a, 'preset', None):
        p = Params(**PRESETS[a.preset])
    for k in ('blemish', 'textured_smooth', 'neutral_gray', 'uniform_skin_tone', 'hand_neutral_gray', 'qxc',
              'gain_neutral_gray', 'gain_textured', 'blemish_gain', 'max_side', 'tile', 'feather', 'lum_keep', 'chroma_keep'):
        v = getattr(a, k, None)
        if v is not None:
            setattr(p, k, v)
    if getattr(a, 'no_protect', False):
        p.protect = False
    return p


def cmd_info(a):
    rows = []
    for key, s in sorted(ALL.items(), key=lambda kv: (kv[1].provider, kv[1].sdk_type, kv[0])):
        rows.append(dict(key=key, sdk_type=s.sdk_type, provider=s.provider, exists=s.exists(), path=str(s.path), note=s.note))
    print(json.dumps(dict(version=__version__, models=rows), indent=1, ensure_ascii=False))
    missing = [r['key'] for r in rows if not r['exists']]
    if missing:
        print(f'\nMISSING model files: {missing}', file=sys.stderr)
    return 0


def cmd_retouch(a):
    r = TuringRetoucher()
    p = _params_from_args(a)
    t = time.time()
    out = r.process_file(a.input, a.output, p, quality=a.quality)
    print(f'{a.input} -> {a.output}  ({out.shape[1]}x{out.shape[0]}, {time.time()-t:.2f}s)')
    return 0


def _iter_images(folder: Path, pattern: str, recursive: bool):
    it = folder.rglob(pattern) if recursive else folder.glob(pattern)
    exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.bmp'}
    for f in sorted(it):
        if f.is_file() and f.suffix.lower() in exts:
            yield f


def cmd_batch(a):
    r = TuringRetoucher()
    p = _params_from_args(a)
    src, dst = Path(a.input), Path(a.output)
    files = list(_iter_images(src, a.glob, a.recursive))
    if not files:
        print(f'no images matching {a.glob} in {src}', file=sys.stderr)
        return 1
    t0 = time.time()
    report = []
    for i, f in enumerate(files, 1):
        rel = f.relative_to(src)
        out_path = dst / rel if a.keep_structure else dst / f.name
        try:
            r.process_file(f, out_path, p, quality=a.quality)
            report.append(dict(file=str(rel), status='ok'))
        except Exception as e:  # keep going on a bad file
            report.append(dict(file=str(rel), status='error', error=repr(e)))
            print(f'[{i}/{len(files)}] FAIL {rel}: {e!r}', file=sys.stderr)
        if i % 20 == 0 or i == len(files):
            print(f'[{i}/{len(files)}] {time.time()-t0:.1f}s', flush=True)
    if a.manifest:
        Path(a.manifest).write_text(json.dumps(dict(params=vars(p), files=report), indent=1, ensure_ascii=False))
    ok = sum(x['status'] == 'ok' for x in report)
    print(f'done: {ok}/{len(report)} ok in {time.time()-t0:.1f}s -> {dst}')
    return 0 if ok == len(report) else 1


def cmd_grid(a):
    import cv2
    from .runtime import imread_rgb
    r = TuringRetoucher()
    img = imread_rgb(a.input).astype(np.float32) / 255.0
    h, w = img.shape[:2]
    if max(h, w) > a.width:
        s = a.width / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    names = a.presets.split(',') if a.presets else ['none', 'natural', 'standard', 'strong', 'neutral_gray', 'textured']
    panels = []
    for n in names:
        p = Params(**PRESETS[n]) if n in PRESETS else Params()
        out = r.process(img, p) if n != 'none' else img
        panel = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.putText(panel, n, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        panels.append(panel)
    cols = min(a.cols, len(panels))
    rows = []
    for i in range(0, len(panels), cols):
        row = panels[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(panels[0]))
        rows.append(np.hstack(row))
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.output, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, a.quality])
    print(f'grid -> {a.output}')
    return 0


def cmd_mask(a):
    import cv2
    from .runtime import imread_rgb
    r = TuringRetoucher()
    img = imread_rgb(a.input).astype(np.float32) / 255.0
    m = r.skin_mask(img, a.region)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.output, (np.clip(m[..., 0], 0, 1) * 255).astype(np.uint8))
    print(f'mask -> {a.output}')
    return 0


def cmd_export_pairs(a):
    from .datasets import DATASET_NOTES, export_pairs
    p = _params_from_args(a)
    manifest = export_pairs(a.input, a.output, p, glob=a.glob, recursive=a.recursive, quality=a.quality,
                            copy_input=a.copy_input, save_masks=a.save_masks, max_side=(a.max_side or None),
                            limit=a.limit, dataset=a.dataset)
    summary = {k: v for k, v in manifest.items() if k != 'files'}
    errs = [f for f in manifest['files'] if f['status'] != 'ok']
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    if errs:
        print(f'{len(errs)} errors, first: {errs[0]}', file=sys.stderr)
    return 0 if not errs else 1


def build_parser():
    ap = argparse.ArgumentParser(prog='turing-retouch', description='图灵精修 retouch SDK (recovered ONNX models)')
    from .datasets import DATASET_NOTES  # noqa: F401  (used by export-pairs choices)
    ap.add_argument('--version', action='version', version=__version__)
    sub = ap.add_subparsers(dest='cmd', required=True)

    sub.add_parser('info').set_defaults(fn=cmd_info)

    def add_params(sp, with_preset=True):
        if with_preset:
            sp.add_argument('--preset', choices=sorted(PRESETS), help='named parameter preset')
        sp.add_argument('--blemish', type=float, help='祛瑕疵 0..100')
        sp.add_argument('--textured_smooth', type=float, help='质感磨皮 0..100')
        sp.add_argument('--neutral_gray', type=float, help='中性灰 0..100')
        sp.add_argument('--uniform_skin_tone', type=float, help='均肤 0..100')
        sp.add_argument('--hand_neutral_gray', type=float, help='手部中性灰 0..100')
        sp.add_argument('--qxc', type=float, help='去瑕疵(residual) 0..100')
        sp.add_argument('--gain_neutral_gray', type=float)
        sp.add_argument('--gain_textured', type=float)
        sp.add_argument('--blemish_gain', type=float)
        sp.add_argument('--lum_keep', type=float, help='luminance component weight (1 = full)')
        sp.add_argument('--chroma_keep', type=float, help='chroma component weight (0.25 default; 1 = raw residual)')
        sp.add_argument('--max_side', type=int, help='downscale long side before inference (0 = full res)')
        sp.add_argument('--tile', type=int, help='tiled inference tile size (e.g. 512)')
        sp.add_argument('--feather', type=int, help='mask feather kernel')
        sp.add_argument('--no-protect', action='store_true', help='do not restrict to skin mask')
        sp.add_argument('--quality', type=int, default=95)

    sp = sub.add_parser('retouch', help='retouch one image')
    sp.add_argument('--input', required=True); sp.add_argument('--output', required=True)
    add_params(sp); sp.set_defaults(fn=cmd_retouch)

    sp = sub.add_parser('batch', help='retouch a folder')
    sp.add_argument('--input', required=True); sp.add_argument('--output', required=True)
    sp.add_argument('--glob', default='*.jpg'); sp.add_argument('--recursive', action='store_true')
    sp.add_argument('--keep-structure', action='store_true'); sp.add_argument('--manifest')
    add_params(sp); sp.set_defaults(fn=cmd_batch)

    sp = sub.add_parser('grid', help='before/after grid of presets')
    sp.add_argument('--input', required=True); sp.add_argument('--output', required=True)
    sp.add_argument('--presets'); sp.add_argument('--cols', type=int, default=3)
    sp.add_argument('--width', type=int, default=1600); sp.add_argument('--quality', type=int, default=88)
    sp.set_defaults(fn=cmd_grid)

    sp = sub.add_parser('mask', help='export skin mask')
    sp.add_argument('--input', required=True); sp.add_argument('--output', required=True)
    sp.add_argument('--region', choices=['face', 'full', 'auto'], default='auto')
    sp.set_defaults(fn=cmd_mask)

    sp = sub.add_parser('export-pairs', help='write (input,target) training pairs')
    sp.add_argument('--input', required=True); sp.add_argument('--output', required=True)
    sp.add_argument('--glob', default='*.jpg'); sp.add_argument('--recursive', action='store_true')
    sp.add_argument('--no-copy-input', dest='copy_input', action='store_false', help='do not copy inputs into out/input; reference source paths in the manifest instead')
    sp.add_argument('--limit', type=int, default=0)
    sp.add_argument('--max-side', type=int, default=0, help='resize both input and target to this long side (0 = keep)')
    sp.add_argument('--save-masks', action='store_true', help='also write the skin mask used for each image')
    sp.add_argument('--dataset', choices=sorted(DATASET_NOTES), help='annotate the manifest with the dataset name')
    add_params(sp); sp.set_defaults(fn=cmd_export_pairs)
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if getattr(a, 'max_side', None) == 0:
        a.max_side = None
    return a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
