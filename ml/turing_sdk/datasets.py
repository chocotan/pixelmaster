"""Dataset → training-pair generators.

Given a folder of source images (Faces-HQ-Retouching, PPR10K, MIT-Adobe FiveK, CRHD-3K, or anything
else), produce:

    out/
      input/    xxx.jpg           ← the network input (the original, optionally resized)
      target/   xxx.jpg           ← 图灵精修 output for the chosen preset (what we distil)
      masks/    xxx.png           ← the skin mask used (optional, --save-masks)
      manifest.json               ← preset, gains, file list, hashes, SDK version

Why this is useful: the recovered 图灵 models are 2.4 MB U-Nets running at ~0.3 s/image on CPU; a
student network trained on (original → 图灵 output) pairs learns the *composite* behaviour
(祛瑕疵 + 质感磨皮 + 中性灰) in a single forward pass, and can be trained on any open dataset without
needing retoucher annotations.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .retouch import Params, TuringRetoucher
from .runtime import imread_rgb, imwrite_rgb

IMG_EXT = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.bmp'}

DATASET_NOTES = {
    'faces-hq': 'Faces-HQ-Retouching-Base-BaidunetDisk (github.com/zdyshine/Faces-HQ-Retouching-Base-BaidunetDIsk): 修图前/修图后 pairs; use the "before" folder as input.',
    'ppr10k': 'PPR10K: 10K RAW portraits with 3 expert retouched targets (a/b/c). Inputs are 16-bit TIFF; the SDK reads them as 8-bit sRGB previews.',
    'fivek': 'MIT-Adobe FiveK: 5K RAW images with 5 expert targets (Expert A is the usual reference); inputs are 16-bit TIFF.',
    'crhd3k': 'CRHD-3K: 3K high-resolution portrait photos (no retoucher targets); 图灵 output becomes the target.',
}


def iter_images(folder: Path, pattern: str = '*', recursive: bool = True):
    it = folder.rglob(pattern) if recursive else folder.glob(pattern)
    for f in sorted(it):
        if f.is_file() and f.suffix.lower() in IMG_EXT:
            yield f


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def export_pairs(src: str | Path, dst: str | Path, params: Params | None = None, *, glob: str = '*',
                 recursive: bool = True, quality: int = 95, copy_input: bool = True, save_masks: bool = False,
                 max_side: int | None = None, limit: int = 0, retoucher: TuringRetoucher | None = None,
                 dataset: str | None = None, log_every: int = 20) -> dict:
    """Run 图灵 on every image under `src` and write (input, target) pairs under `dst`.

    `max_side` here (if given) resizes BOTH input and target to a long-side cap so pairs stay aligned
    and training is cheap; the SDK's own inference downscale is `params.max_side`.
    """
    src, dst = Path(src), Path(dst)
    in_dir, tg_dir = dst / 'input', dst / 'target'
    mk_dir = dst / 'masks' if save_masks else None
    in_dir.mkdir(parents=True, exist_ok=True); tg_dir.mkdir(parents=True, exist_ok=True)
    if mk_dir:
        mk_dir.mkdir(parents=True, exist_ok=True)
    params = params or Params()
    r = retoucher or TuringRetoucher(params)
    files = list(iter_images(src, glob, recursive))
    if limit:
        files = files[:limit]
    t0 = time.time()
    entries = []
    for i, f in enumerate(files, 1):
        rel = f.relative_to(src).with_suffix('.jpg')
        row = dict(file=str(f.relative_to(src)), status='ok')
        try:
            rgb = imread_rgb(f)
            h, w = rgb.shape[:2]
            if max_side and max(h, w) > max_side:
                s = max_side / max(h, w)
                rgb = cv2.resize(rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            rgb01 = rgb.astype(np.float32) / 255.0
            out, _ = r.process(rgb01, params, return_steps=True)
            imwrite_rgb(tg_dir / rel, (out * 255.0 + 0.5).astype(np.uint8), quality=quality)
            if copy_input:
                imwrite_rgb(in_dir / rel, rgb, quality=quality)
            else:
                row['input_path'] = str(f.resolve())
            if mk_dir is not None:
                m = r.skin_mask(rgb01)
                (mk_dir / rel).with_suffix('.png').parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str((mk_dir / rel).with_suffix('.png')), (np.clip(m[..., 0], 0, 1) * 255).astype(np.uint8))
            row.update(width=rgb.shape[1], height=rgb.shape[0])
        except Exception as e:
            row.update(status='error', error=repr(e))
        entries.append(row)
        if i % log_every == 0 or i == len(files):
            ok = sum(e['status'] == 'ok' for e in entries)
            print(f'[{i}/{len(files)}] ok={ok} {time.time()-t0:.1f}s', flush=True)
    ok = sum(e['status'] == 'ok' for e in entries)
    manifest = dict(
        sdk='turing_sdk', preset=vars(params), dataset=dataset, dataset_note=DATASET_NOTES.get(dataset, ''),
        source=str(src.resolve()), copy_input=copy_input, quality=quality, max_side=max_side,
        count=len(entries), ok=ok, elapsed_sec=round(time.time() - t0, 1), files=entries,
        layout={'input': 'input/', 'target': 'target/', 'masks': 'masks/' if save_masks else None},
        semantics='target = 图灵精修 composite output (祛瑕疵/质感磨皮/中性灰/均肤) for the preset above; '
                  'input = original dataset image. Train image-to-image (e.g. U-Net/Pix2Pix) to distil the behaviour.',
    )
    (dst / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest
