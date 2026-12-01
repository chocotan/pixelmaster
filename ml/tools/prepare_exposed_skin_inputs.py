#!/usr/bin/env python3
"""Prepare exposed-skin INPUTS and masks, never retouch targets or training.

Native302 skin minus an external-contour-filled, dilated face24 exclusion recalls
small hands, arms, legs and necks without requiring body30/full32 agreement. Full32
is measured only for QA. This is a named engineering mask adaptation, not original
GUI BodyMask parity. All components of a source retain one dataset-prefixed group.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from gen_pairs_gpu import atomic_json, atomic_png, pending
from turing_sdk.models import get
from turing_sdk.runtime import Runtime, imread_rgb, run_dynamic

MODEL_KEYS = ('skin_seg_native', 'skin_face_seg', 'skin_full_seg')
LOCAL = threading.local()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def probability(value, shape=None):
    a = np.asarray(value, dtype=np.float32)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if (a.ndim != 2 or not a.size or (shape is not None and a.shape != shape)
            or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1):
        raise ValueError('mask must be a matching finite HxW probability in [0,1]')
    return a


def whole_face_exclusion(face_probability):
    """Fill actual external contours, including eyes/brows/nose/lip holes, then dilate7."""
    face = probability(face_probability)
    binary = (face > .1).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(face.shape, np.uint8)
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return cv2.dilate(filled, np.ones((7, 7), np.uint8), iterations=1).astype(bool)


def exposed_components(native_probability, face_exclusion, max_components=2):
    """Return up to two disjoint label components; allow small32px skin regions."""
    skin = probability(native_probability)
    excluded = np.asarray(face_exclusion, dtype=bool)
    if excluded.shape != skin.shape:
        raise ValueError('face exclusion shape mismatch')
    hard = ((skin > .8) & ~excluded).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
    chosen = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area >= 32 and max(width, height) >= 12:
            chosen.append(dict(label=label, bbox_audit_xywh=[x, y, width, height], pixels=area))
    chosen.sort(key=lambda c: (-c['pixels'], c['bbox_audit_xywh'][1], c['bbox_audit_xywh'][0]))
    return chosen[:max_components], labels


def verified_sources(coverage, dataset_prefix, limit=0):
    """Reject traversal, duplicate sources, changed files and namespace collisions."""
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', dataset_prefix):
        raise ValueError('dataset-prefix must be a safe explicit namespace')
    root = Path(coverage['source']).resolve(strict=True)
    output, seen_paths, seen_groups = [], set(), set()
    selected = sorted(coverage['images'], key=lambda r: r.get('relative_path', ''))
    if limit:
        selected = selected[:limit]
    for item in selected:
        # Coverage's candidate flag is deliberately ignored, including body30 negatives.
        relative = Path(item.get('relative_path', ''))
        if not str(relative) or relative.is_absolute() or '..' in relative.parts:
            raise ValueError('source relative path traversal/absolute path rejected')
        expected = (root / relative).resolve(strict=True)
        original = Path(item['path']).resolve(strict=True)
        if root not in expected.parents or expected != original or not original.is_file():
            raise ValueError('coverage source path does not match source root/relative path')
        if original.suffix.lower() not in ('.png', '.jpg', '.jpeg') or pending(original):
            raise ValueError('source is not a completed ordinary image')
        expected_hash = item.get('source_sha256', '')
        if not re.fullmatch(r'[0-9a-f]{64}', expected_hash) or sha(original) != expected_hash:
            raise ValueError('source SHA256 mismatch')
        # Preserve familiar FFHQ IDs; append path hash to prevent collisions in other trees.
        identity = re.sub(r'[^A-Za-z0-9_-]', '_', original.stem)
        group = dataset_prefix + '--' + identity + '--' + hashlib.sha256(relative.as_posix().encode()).hexdigest()[:12]
        if original in seen_paths or group in seen_groups:
            raise ValueError('duplicate source or group ID')
        seen_paths.add(original); seen_groups.add(group)
        output.append(dict(path=original, relative=relative.as_posix(), sha256=expected_hash, group=group,
                           source_shape=item.get('source_shape')))
    output.sort(key=lambda r: r['relative'])
    return output[:limit] if limit else output


def crop_geometry(component, audit_shape, native_shape, context=1.5):
    """Audit bounding box -> native square with context, clamped without resizing source."""
    ah, aw = audit_shape; nh, nw = native_shape
    x, y, width, height = component['bbox_audit_xywh']
    side = min(min(nh, nw), max(16, math.ceil(max(width * nw / aw, height * nh / ah) * context)))
    cx, cy = (x + width / 2) * nw / aw, (y + height / 2) * nh / ah
    left = min(max(round(cx - side / 2), 0), nw - side)
    top = min(max(round(cy - side / 2), 0), nh - side)
    return [int(left), int(top), int(side), int(side)]


def crop_aligned(rgb, soft_scene_mask, face_exclusion, xywh, size=512):
    """Sample mask and face at the same native crop coordinates as the retained RGB."""
    scene = probability(soft_scene_mask)
    excluded = np.asarray(face_exclusion, bool)
    if excluded.shape != scene.shape:
        raise ValueError('scene and face geometry mismatch')
    h, w = rgb.shape[:2]; x, y, cw, ch = map(int, xywh)
    if cw != ch or not (0 <= x < x + cw <= w and 0 <= y < y + ch <= h):
        raise ValueError('invalid native square crop')
    pixels = rgb[y:y+ch, x:x+cw]
    resized = cv2.resize(pixels, (size, size), interpolation=cv2.INTER_AREA)
    # Pixel-center transform maps through source native coordinates to audit samples.
    xx = ((x + (np.arange(size, dtype=np.float32) + .5) * cw / size) * scene.shape[1] / w - .5)
    yy = ((y + (np.arange(size, dtype=np.float32) + .5) * ch / size) * scene.shape[0] / h - .5)
    mapx, mapy = np.meshgrid(xx, yy)
    allowed = scene * (~excluded)
    mask = cv2.remap(allowed, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    face = cv2.remap(excluded.astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_REPLICATE).astype(bool)
    mask[face] = 0  # forbid interpolated nonzero values leaking into whole-face protection.
    return resized, np.clip(mask, 0, 1), face


def prepare_source(item, out, provider, runner=None):
    path = item['path']; group = item['group']
    if sha(path) != item['sha256']:
        raise ValueError('source changed before preparation')
    rgb = imread_rgb(path); h, w = rgb.shape[:2]
    if item.get('source_shape') and list(rgb.shape) != item['source_shape']:
        raise ValueError('coverage source dimensions changed')
    if min(h, w) < 16:
        raise ValueError('source too small to decode a useful native patch')
    audit_wh = (max(1, round(w * 512 / max(h, w))), max(1, round(h * 512 / max(h, w))))
    audit = cv2.resize(rgb, audit_wh, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if runner is None:
        if not hasattr(LOCAL, 'runtime'):
            LOCAL.runtime = Runtime(threads=2, provider=provider)
        rt = LOCAL.runtime
        runner = lambda key, fixed=None: run_dynamic(rt, key, audit, max_side=None, fixed_size=fixed)
    native = probability(runner('skin_seg_native', (608, 608)), audit.shape[:2])
    face_prob = probability(runner('skin_face_seg'), audit.shape[:2])
    full = probability(runner('skin_full_seg'), audit.shape[:2])  # QA only, never mandatory product.
    exclusion = whole_face_exclusion(face_prob)
    components, labels = exposed_components(native, exclusion)
    records = []
    for index, component in enumerate(components):
        key = group + '--component' + str(index)
        crop = crop_geometry(component, audit.shape[:2], (h, w))
        pixels, mask, face_crop = crop_aligned(rgb, native, exclusion, crop)
        mask_bytes = np.rint(mask * 255).astype(np.uint8)
        if not np.any(mask_bytes):
            continue
        input_rel, mask_rel = 'inputs/' + key + '.png', 'masks/' + key + '.png'
        atomic_png(out / input_rel, pixels); atomic_png(out / mask_rel, mask_bytes)
        region = labels == component['label']
        record = dict(schema=1, id=key, status='input_and_mask_only_no_teacher_target',
                      source=str(path), source_sha256=item['sha256'], relative_path=item['relative'],
                      source_group_id=group, source_shape=list(rgb.shape), audit_shape=list(audit.shape),
                      component=component, crop_native_xywh=crop, context_factor=1.5,
                      resize=[512, 512], scaleup=bool(crop[2] < 512), scale_factor=512/crop[2],
                      mask='native302 * outside_contour_filled_dilated7_face24; full32_QA_only',
                      component_face_overlap_pixels=int((region & exclusion).sum()),
                      output_face_overlap_nonzero_pixels=int(np.count_nonzero(mask_bytes[face_crop])),
                      qa_full32_component_mean=float(full[region].mean()),
                      qa_full32_confident_overlap=float((full[region] > .8).mean()),
                      artifacts={input_rel:sha(out/input_rel), mask_rel:sha(out/mask_rel)})
        atomic_json(out / 'records' / (key + '.json'), record)
        records.append(record)
    if sha(path) != item['sha256'] or pending(path):
        raise ValueError('source changed during preparation; group will not commit')
    # No component labels overlap; contextual square crops may overlap intentionally.
    pair_crop_overlap = []
    for i, a in enumerate(records):
        for b in records[i+1:]:
            ax,ay,aw,ah = a['crop_native_xywh']; bx,by,bw,bh = b['crop_native_xywh']
            area=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
            pair_crop_overlap.append(dict(ids=[a['id'],b['id']], contextual_crop_intersection_pixels=area,
                                          selected_component_overlap_pixels=0))
    group_record = dict(schema=1, source_group_id=group, source=str(path), source_sha256=item['sha256'],
                        records=[dict(id=r['id'], path='records/'+r['id']+'.json',
                                      sha256=sha(out/'records'/(r['id']+'.json'))) for r in records],
                        no_face_overlap=all(r['output_face_overlap_nonzero_pixels']==0 for r in records),
                        selected_components_disjoint=True, contextual_crop_overlap=pair_crop_overlap,
                        split_rule='All records of this source_group_id must stay in one train/val partition',
                        status='input_group_complete' if records else 'no_qualified_component')
    atomic_json(out / 'groups' / (group + '.json'), group_record)
    return group_record


def render_contact(out, groups):
    records = [entry for g in groups for entry in g['records']][:12]
    if not records:
        return
    panels = []
    for entry in records:
        r = json.loads((out / entry['path']).read_text())
        a, b = [out / rel for rel in r['artifacts']]
        rgb = Image.open(a).convert('RGB').resize((320,320))
        mask = Image.open(b).convert('RGB').resize((320,320))
        panel = Image.new('RGB',(640,354),(22,26,32));panel.paste(rgb,(0,34));panel.paste(mask,(320,34))
        ImageDraw.Draw(panel).text((8,8),r['id'][:72]+' | RGB / exposed-skin mask',fill=(245,247,250))
        panels.append(panel)
    sheet = Image.new('RGB',(1280,354*((len(panels)+1)//2)),(22,26,32))
    for i,panel in enumerate(panels):sheet.paste(panel,((i%2)*640,(i//2)*354))
    sheet.save(out/'contact.jpg',quality=94)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coverage',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--dataset-prefix',required=True)
    parser.add_argument('--limit',type=int,default=0,help='maximum source images;0=all coverage entries')
    parser.add_argument('--gpu',choices=['0','1','cpu'],default='cpu')
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args(argv)
    if args.limit < 0 or args.workers < 1:
        parser.error('limit must be nonnegative and workers positive')
    provider='CPUExecutionProvider'
    if args.gpu!='cpu':
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,args.gpu):
            raise ValueError('CUDA_VISIBLE_DEVICES conflicts with requested physical GPU')
        os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
        import onnxruntime as ort
        if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('CUDA provider unavailable')
        provider='CUDAExecutionProvider'
    cv2.setNumThreads(2)
    coverage=json.loads(args.coverage.read_text())
    sources=verified_sources(coverage,args.dataset_prefix,args.limit)
    out=args.out.absolute()
    if out.exists():
        if out.is_symlink() or not out.is_dir() or any(out.iterdir()):
            raise FileExistsError('out must be a new or existing empty ordinary directory')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.preparation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        models={key:sha(get(key).path) for key in MODEL_KEYS}
        source_hashes={key:sha(ROOT/'turing_sdk'/(key+'.py')) for key in ('runtime','models')}
        source_hashes['atomic_helpers']=sha(ROOT/'tools/gen_pairs_gpu.py')
        source_hashes['generator']=sha(Path(__file__))
        manifest=dict(schema=1,status='preparing_input_masks_only',dataset_prefix=args.dataset_prefix,
                      coverage=str(args.coverage.resolve()),coverage_sha256=sha(args.coverage),
                      source_root=str(Path(coverage['source']).resolve()),source_count=len(sources),
                      sources=[dict(path=str(s['path']),sha256=s['sha256'],source_group_id=s['group']) for s in sources],
                      models=models,source_sha256=source_hashes,provider=provider,
                      criteria=dict(audit_long_side=512,native_fixed_size=[608,608],native_threshold=.8,
                                    face_threshold=.1,face_external_contours_filled=True,face_dilation=7,
                                    min_component_pixels=32,min_component_long_side=12,max_components_per_source=2,
                                    crop_context=1.5,output_size=512,full32='QA_only_not_multiplied'),
                      scope='engineering exposed skin input selection; no teacher targets, no originalGUI qualification',
                      split_rule='group by dataset-prefixed source_group_id before train/val split')
        atomic_json(out/'preparation_manifest.json',manifest)
        started=time.monotonic();groups=[];errors=[]
        def work(item):
            try:return prepare_source(item,out,provider),None
            except Exception as exc:return None,dict(source=str(item['path']),error=repr(exc))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i,(group,error) in enumerate(pool.map(work,sources),1):
                if error:errors.append(error)
                else:groups.append(group)
                if i%25==0 or i==len(sources):
                    print(f'{i}/{len(sources)} sources; groups={sum(bool(g["records"]) for g in groups)} '
                          f'inputs={sum(len(g["records"]) for g in groups)} errors={len(errors)}',flush=True)
        for key,expected in models.items():
            if sha(get(key).path)!=expected:raise RuntimeError('model changed during input preparation')
        for key,expected in source_hashes.items():
            path=Path(__file__) if key=='generator' else ROOT/'tools/gen_pairs_gpu.py' if key=='atomic_helpers' else ROOT/'turing_sdk'/(key+'.py')
            if sha(path)!=expected:raise RuntimeError('source implementation changed during preparation')
        render_contact(out,groups)
        result=dict(schema=1,status='complete' if not errors else 'incomplete',sources_checked=len(sources),
                    source_groups_with_inputs=sum(bool(g['records']) for g in groups),
                    inputs=sum(len(g['records']) for g in groups),groups_sha256={g['source_group_id']:sha(out/'groups'/(g['source_group_id']+'.json')) for g in groups},
                    all_face_excluded=all(g['no_face_overlap'] for g in groups),errors=errors,
                    elapsed_seconds=time.monotonic()-started,teacher_targets_created=0)
        atomic_json(out/'preparation_summary.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='groups_sha256'},indent=2),flush=True)
        return int(bool(errors))


if __name__=='__main__':raise SystemExit(main())
