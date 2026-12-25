"""Train an isolated RetouchUNetV2 candidate. No writes to deployment directories."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from filelock import FileLock
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, WeightedRandomSampler

import retouch_objective as objective
import retouch_quality as quality

ML = Path(__file__).resolve().parents[1]


def __getattr__(name):
    # Archived hand-run tools use candidate.base. Baselines and data checks need no trainer.
    if name == 'base':
        import train_retouch_v2
        return train_retouch_v2
    raise AttributeError(name)


def atomic(path, write, *, rolling=False):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    stream = tmp.open('xb')
    try:
        with stream as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        if rolling:
            os.replace(tmp, path)
        else:
            # Link only if the destination is absent, including dangling symlinks.
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode() + b'\n'
    atomic(path, lambda f: f.write(data))


def ml_path(path):
    if any(s in path.as_posix().lower() for s in ('qyg','blemish')):
        raise ValueError('Reserved source or run path')
    resolved = path.resolve()
    if not resolved.is_relative_to(ML) or any(s in resolved.as_posix().lower() for s in ('qyg','blemish')):
        raise ValueError(f'Outside permitted ML paths: {path}')
    return resolved


def validation_source(directory, data, meta, group):
    # Keep independently prepared manifests distinct even when they share a dataset.
    known, _ = objective.group_identity(data['feature'], group)
    domain = objective.source_domain(meta.get('source_id'), meta.get('dataset_id'),
                                     data.get('source_id'), data.get('dataset_id'), known)
    if not directory or '::' in directory:
        raise ValueError(f'Invalid source directory: {directory}')
    return f'{directory}::{domain}'


def split_records(args):
    """A missing group/label or missing pair is not a reason to invent a split."""
    groups, group_sources, images, sources = {}, {}, {}, {}
    train, val = [], []
    for spec in args.sources:
        directory, colon, weight = spec.rpartition(':')
        if not colon:
            directory, weight = spec, 1
        weight = float(weight)
        folder = ml_path(ML / directory)
        relative = folder.relative_to(ML)
        if relative.parts[:2] == ('data', 'models') and relative.parts[2:3] != (args.feature,):
            raise ValueError(f'Source path does not match feature: {relative}')
        source = relative.as_posix()
        if source in sources or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f'Invalid or repeated source: {spec}')
        raw = ml_path(folder / 'manifest.json').read_bytes()
        data = json.loads(raw)
        if data.get('feature') != args.feature or data.get('mask_kind') != args.mask_kind:
            raise ValueError(f'Expected feature={args.feature}, mask_kind={args.mask_kind} in {source}')
        files = hashlib.sha256()
        labels = Counter()
        manifest_val = []
        seen = set()
        for split, output in [('train', train), ('val', val)]:
            for key in data[split]:
                if not isinstance(key, str) or Path(key).name != key or not key or key in seen:
                    raise ValueError(f'Invalid/duplicate item in {source}: {key}')
                seen.add(key)
                meta = data['items'][key]
                if meta.get('id', key) != key:
                    raise ValueError(f'Item ID does not match filename: {source}/{key}')
                group = meta.get('group') or meta.get('group_id')
                positive = meta.get('is_positive')
                if not isinstance(group, str) or not group.strip() or type(positive) is not bool:
                    raise ValueError(f'Need explicit group and bool is_positive for {source}/{key}')
                if meta.get('group_id') is not None and meta['group_id'] != group:
                    raise ValueError(f'Conflicting groups for {source}/{key}')
                original_group = group
                _, group = objective.group_identity(data['feature'], original_group)
                if groups.setdefault(group, split) != split:
                    raise ValueError(f'Source group crosses splits: {original_group}')
                labels[f'{split}_{"pos" if positive else "neg"}'] += 1
                source_id = validation_source(source, data, meta, group)
                domain = source_id.rpartition('::')[2]
                if group_sources.setdefault(group, domain) != domain:
                    raise ValueError(f'Conflicting actual sources for {source}/{group}')
                if split == 'val':
                    manifest_val.append(dict(source_id=source_id, key=key, is_positive=positive, group=group))
                row = dict(key=key, source_id=source_id, directory=source, weight=weight, is_positive=positive, mask=None,
                           group=group, original_group=original_group,
                           exposure=bool(meta.get('historical_train') or meta.get('historical_training')))
                difficulty = meta.get('difficulty')
                if difficulty is not None:
                    if isinstance(difficulty, str) and difficulty.strip():
                        row['difficulty'] = difficulty.strip()
                    elif type(difficulty) in (int, float) and math.isfinite(difficulty):
                        row['difficulty'] = difficulty
                    else:
                        raise ValueError(f'Invalid difficulty: {source}/{key}')
                size = None
                input_pixels = None
                for field in ('input', 'target', 'mask'):
                    if field == 'mask' and args.in_ch == 3:
                        continue
                    f = ml_path(folder / ('masks' if field == 'mask' else field) / f'{key}.png')
                    raw_image = f.read_bytes()
                    mode = cv2.IMREAD_GRAYSCALE if field == 'mask' else cv2.IMREAD_COLOR
                    image = cv2.imdecode(np.frombuffer(raw_image, np.uint8), mode)
                    if image is None or (size is not None and image.shape[:2] != size):
                        raise ValueError(f'Unreadable or misaligned pair: {f}')
                    size = image.shape[:2]
                    if split == 'val' and size != (args.native_size, args.native_size):
                        raise ValueError(f'Validation must be native resolution: {f}')
                    if field == 'input':
                        input_pixels = image
                    if field == 'target' and not positive and not np.array_equal(input_pixels, image):
                        raise ValueError(f'Negative target differs from input: {f}')
                    if field == 'mask' and not np.any(image):
                        raise ValueError(f'Use all-zero masks as separate bypass probes: {f}')
                    if field != 'mask':
                        # PNG encoding can differ for the same pixels. Identity negatives share both fields.
                        identity = (size, hashlib.sha256(image).digest())
                        owner = (source, split, key)
                        previous = images.setdefault(identity, owner)
                        if previous != owner:
                            raise ValueError(f'Duplicate input or target: {previous} and {owner}')
                    files.update(hashlib.sha256(raw_image).digest())
                    row[field] = str(f)
                output.append(row)
        if not labels['train_pos'] or not labels['val_pos']:
            raise ValueError(f'Missing training or validation positives in {source}')
        sources[source] = dict(weight=weight, manifest_sha256=hashlib.sha256(raw).hexdigest(),
                               ordered_files_sha256=files.hexdigest(), counts=dict(labels),
                               val_binding=objective.selection_binding(manifest_val))
    return train, val, sources


class LabelledPairs(torch.utils.data.Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return (*self.pairs[index], self.pairs.records[index]['is_positive'])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feature', required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--sources', nargs='+', required=True, help='ML-relative paired directories, optional :weight suffix')
    p.add_argument('--device', required=True, help='cpu with CUDA hidden, or cuda:0 with one explicit GPU UUID')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, help='Stop after this completed epoch, retaining the original schedule')
    p.add_argument('--quality-contract', help='Reviewed ML-relative plan and evidence references; required to train')
    p.add_argument('--preflight', action='store_true', help='Inspect data and report admission without starting a run')
    p.add_argument('--in-ch', type=int, choices=(3, 4), default=4)
    p.add_argument('--stages', type=int, choices=(4, 5), default=4)
    p.add_argument('--mask-kind', required=True)
    for key, value in [('base', 32), ('native-size', 512), ('crop', 384), ('epochs', 36),
                       ('steps-per-epoch', 260), ('batch', 12), ('seed', 2026), ('workers', 0)]:
        p.add_argument('--' + key, type=int, default=value)
    for key, value in [('lr', 3e-4), ('act-thr-u8', 3.), ('effect-crop-prob', .8), ('w-mag', .020),
                       ('w-cos', .030), ('w-bg', .65), ('w-neg', .90), ('darken-only-penalty', 0.)]:
        p.add_argument('--' + key, type=float, default=value)
    a = p.parse_args()
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', v) for v in (a.feature, a.run_id)):
        p.error('feature and run-id must be single names')
    if any(s in a.feature.lower() for s in ('qyg', 'blemish')):
        p.error('This feature has a separate trainer or external owner')
    if not a.mask_kind.strip() or (a.mask_kind == 'none') != (a.in_ch == 3):
        p.error('Use mask-kind none for RGB and a named mask for RGB+mask')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if a.device == 'cpu':
        if visible != '':
            p.error('Set CUDA_VISIBLE_DEVICES empty for CPU runs')
    elif a.device != 'cuda:0' or not re.fullmatch(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', visible or ''):
        p.error('Use cuda:0 with a single full GPU UUID in CUDA_VISIBLE_DEVICES')
    if any(isinstance(v, (int, float)) and (not math.isfinite(v) or v < 0) for v in vars(a).values()):
        p.error('Negative or nonfinite hyperparameter')
    if not all((a.crop, a.native_size, a.base, a.epochs, a.steps_per_epoch, a.batch, a.lr, a.act_thr_u8)):
        p.error('Training sizes, rate and threshold must be positive')
    if a.crop > a.native_size or a.crop % 32 or a.native_size % 32 or a.effect_crop_prob > 1:
        p.error('Require crop <= native-size, multiples of 32, and a valid crop probability')
    if a.preflight and a.resume:
        p.error('Preflight checks data admission only; do not combine with --resume')
    if a.seed >= 2**32:
        p.error('NumPy seed must fit unsigned 32 bits')
    if a.stop_after is not None and not 0 < a.stop_after <= a.epochs:
        p.error('stop-after must be a valid epoch')
    return a


@torch.inference_mode()
def comparison_sheets(model, device, val, args, run):
    # Include both labels and more than one source when available. Metrics use the full original arrays.
    examples = objective._stratified(val, min(8, len(val)), args.seed, args.native_size, args.in_ch)
    w = min(max(args.native_size, 96), 512)
    sheets = [Image.new('RGB', (3 * w, len(examples) * w + 24)) for _ in range(2)]
    for sheet, label in zip(sheets, ['Input / model / target', 'Input / abs(model-input) x8 / abs(target-input) x8']):
        ImageDraw.Draw(sheet).text((2, 2), label, fill='white')
    model.eval()
    for i, rec in enumerate(examples):
        src, tgt, mask = objective._load_pair(rec, args.native_size, args.in_ch)
        inputs = np.dstack((src, mask)) if args.in_ch == 4 else src
        tensor = torch.from_numpy(inputs).permute(2, 0, 1)[None].contiguous().to(device)
        pred = model(tensor)[0].cpu().permute(1, 2, 0).numpy().clip(0, 1)
        for sheet, row in zip(sheets, [(src, pred, tgt), (src, abs(pred-src)*8, abs(tgt-src)*8)]):
            for col, pixels in enumerate(row):
                img = Image.fromarray(np.rint(pixels.clip(0, 1) * 255).astype(np.uint8))
                sheet.paste(img.resize((w, w)), (w * col, 24 + w * i))
    for sheet, name in zip(sheets, ['compare.png', 'difference-x8.png']):
        atomic(run / name, lambda f: sheet.save(f, format='PNG'))
    save_json(run / 'sheet_rows.json', [[r['source_id'], r['key'], r['is_positive']] for r in examples])


def run_fingerprint(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()


def ema_digest(weights):
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        header = json.dumps([name, str(value.dtype), list(value.shape)], ensure_ascii=True)
        digest.update(header.encode('ascii'))
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def select_epoch(epoch, metrics, research_min, best):
    score = metrics['selection_score']
    passed = metrics['quality_review']['passed'] is True
    if research_min is None or score < research_min['score']:
        research_min = dict(epoch=epoch, score=score, quality_passed=passed, publishable=False)
    if passed and (best is None or score < best['score']):
        best = dict(epoch=epoch, score=score, metrics=metrics)
    return research_min, best


def check_epoch_records(run, last, review, baseline):
    # last.pt commits before the JSON. Only its own missing record can be repaired.
    epoch = last['epoch']
    current = run / f'epoch-{epoch:04d}.json'
    prior = {run / f'epoch-{i:04d}.json' for i in range(1, epoch)}
    existing = set(run.glob('epoch-*.json'))
    if existing - {current} != prior or any(p.is_symlink() for p in existing):
        raise RuntimeError('Missing or newer epoch records; refusing to overwrite history')
    record = last['epoch_record']
    if (record['fingerprint'] != last['fingerprint'] or record['epoch'] != epoch
            or (current in existing and quality.digest(json.loads(current.read_bytes())) != quality.digest(record))):
        raise RuntimeError('Checkpoint and epoch record disagree')
    if ema_digest(last['ema']) != record['ema_sha256']:
        raise RuntimeError('Checkpoint EMA differs from its epoch record')
    research_min = winner = winner_sha = None
    for i in range(1, epoch + 1):
        row = record if i == epoch else json.loads((run / f'epoch-{i:04d}.json').read_bytes())
        metrics = row['metrics']
        if (type(row['epoch']) is not int or row['epoch'] != i or row['fingerprint'] != last['fingerprint']
                or quality.digest(metrics['quality_review']) != quality.digest(quality.review_epoch(metrics, review, baseline))):
            raise RuntimeError(f'Invalid epoch record or quality review: {i}')
        research_min, winner = select_epoch(i, metrics, research_min, winner)
        if winner is not None and winner['epoch'] == i:
            winner_sha = row['ema_sha256']
    best = last['best']
    if (quality.digest(last['research_min']) != quality.digest(research_min)
            or (winner is None) != (best is None)
            or (winner is not None and (best['fingerprint'] != last['fingerprint']
                or quality.digest({k: best[k] for k in winner}) != quality.digest(winner)
                or ema_digest(best['model']) != winner_sha))):
        raise RuntimeError('Replayed research minimum or qualified winner disagrees with checkpoint')
    return current if current not in existing else None


def check_resume_outputs(run):
    if os.path.lexists(run / 'evaluation.json'):
        raise RuntimeError('Completed runs cannot be resumed')
    for name in ('ckpt/final.pt', 'ckpt/best.pt', 'compare.png', 'difference-x8.png', 'sheet_rows.json'):
        if os.path.lexists(run / name):
            raise RuntimeError(f'Partial finalization: preserving {name}; manual reconciliation required')


def load_recovery(run, contract, fingerprint, baseline):
    check_resume_outputs(run)
    config, checkpoint = run / 'run.json', run / 'ckpt/last.pt'
    if ml_path(config) != config or ml_path(checkpoint) != checkpoint:
        raise ValueError('Recovery files must not be symlinks')
    if run_fingerprint(json.loads(config.read_bytes())) != fingerprint:
        raise RuntimeError('Data, code, configuration or device changed')
    last = torch.load(checkpoint, map_location='cpu', weights_only=True)
    best = last['best']
    if last['fingerprint'] != fingerprint or (best is not None and best['fingerprint'] != fingerprint):
        raise RuntimeError('Recovery point or embedded best belongs to another run')
    epoch = last['epoch']
    if (type(epoch) is not int or not 1 <= epoch <= contract['epochs']
            or type(last['ema_updates']) is not int or last['ema_updates'] != epoch * contract['steps_per_epoch']
            or type(last['scheduler']['last_epoch']) is not int or last['scheduler']['last_epoch'] != epoch):
        raise RuntimeError('Recovery point is not a completed epoch')
    missing = check_epoch_records(run, last, contract['review'], baseline)
    return last, missing


def main():
    args = parse_args()
    run = ML / 'runs/retouch_candidate' / args.run_id
    if args.preflight:
        return admit_candidate(args, run)
    ckpt = run / 'ckpt'
    lock = run.parent / f'.{args.run_id}.lock'
    if ml_path(ckpt) != ckpt or ml_path(lock) != lock:
        raise ValueError('Run, checkpoint and lock paths must not be symlinks')
    # Reject duplicate writers before loading the dataset or initializing a device.
    with FileLock(lock, timeout=0):
        if args.resume:
            check_resume_outputs(run)
            if not (ckpt / 'last.pt').is_file():
                raise RuntimeError('No recovery point for this run')
        elif os.path.lexists(run):
            raise FileExistsError(f'Run already exists: {args.run_id}')
        admit_candidate(args, run)


def admit_candidate(args, run):
    device = torch.device(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train, val, sources = split_records(args)
    task = quality.requirements(args, sources, val, train)
    if not args.quality_contract:
        print(json.dumps(dict(admitted=False, reason='quality_contract_required', task=task,
                              exposed_validation=sum(r['exposure'] for r in val))), flush=True)
        if args.preflight:
            return
        raise SystemExit('Training requires a reviewed --quality-contract')
    try:
        review_path = ml_path(ML / args.quality_contract)
        review, baseline = quality.admission(review_path, task, val)
    except (ValueError, TypeError, KeyError, OSError, AttributeError) as error:
        print(json.dumps(dict(admitted=False, reason=str(error), task=task)), flush=True)
        raise SystemExit(2) from None
    if args.preflight:
        print(json.dumps({'admitted': True, 'scope': 'data_and_quality_only',
                          'plan_sha256': quality.digest(review['plan']), 'sources': sources}), flush=True)
        return
    if device.type == 'cuda':
        if torch.cuda.device_count() != 1:
            raise RuntimeError('Expected exactly one visible GPU')
        actual = str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-').lower()
        if f'GPU-{actual}' != os.environ['CUDA_VISIBLE_DEVICES']:
            raise RuntimeError('CUDA device does not match the requested physical GPU')
        torch.cuda.set_device(device)
    import train_retouch_v2 as base
    contract = {k: v for k, v in vars(args).items() if k not in ('resume', 'stop_after', 'preflight', 'sources')}
    contract['review'] = review
    contract.update(sources=sources, source_order=list(sources), python=platform.python_version(), torch=str(torch.__version__),
                    numpy=np.__version__, opencv=cv2.__version__, onnx=onnx.__version__, ort=ort.__version__,
                    device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine(),
                    cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'], precision='float32', amp=False,
                    torch_threads=torch.get_num_threads(), resume_granularity='completed_epoch',
                    cuda_runtime=torch.version.cuda if device.type == 'cuda' else None,
                    cudnn=torch.backends.cudnn.version() if device.type == 'cuda' else None,
                    code={Path(f).name: base.file_sha256(Path(f)) for f in (__file__, base.__file__, objective.__file__, quality.__file__)})
    fingerprint = run_fingerprint(contract)
    train_candidate(args, device, run, contract, fingerprint, baseline, train, val, review_path, base)


def train_candidate(args, device, run, contract, fingerprint, baseline, train, val, review_path, base):
    review, sources = contract['review'], contract['sources']
    task = review['plan']['task']
    ckpt = run / 'ckpt'
    if args.resume:
        last, missing = load_recovery(run, contract, fingerprint, baseline)
    else:
        run.mkdir(parents=True, exist_ok=False)
        ckpt.mkdir()
        save_json(run / 'run.json', contract)
        last = None
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    dataset = LabelledPairs(base.RetouchV2Dataset(train, crop=args.crop, native_size=args.native_size, in_ch=args.in_ch,
                            effect_crop_prob=args.effect_crop_prob, act_thr=args.act_thr_u8 / 255.))
    sampler = WeightedRandomSampler([row['weight'] for row in train], args.steps_per_epoch * args.batch,
                                    replacement=True, generator=rng)
    loader = DataLoader(dataset, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        generator=rng, persistent_workers=False, pin_memory=device.type == 'cuda')
    model = base.RetouchUNetV2(in_ch=args.in_ch, base=args.base, stages=args.stages, residual_scale=1.).to(device)
    ema = base.ModelEMA(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * .03)
    start, research_min, best = 0, None, None
    if last is not None:
        start, research_min, best = last['epoch'], last['research_min'], last['best']
        if args.stop_after and args.stop_after <= start:
            raise ValueError('stop-after must advance the checkpoint')
        if best is not None:
            model.load_state_dict(best['model'], strict=True)
        model.load_state_dict(last['model'])
        ema.ema.load_state_dict(last['ema'])
        ema.updates = last['ema_updates']
        opt.load_state_dict(last['optimizer'])
        schedule.load_state_dict(last['scheduler'])
        random.setstate(last['python_rng'])
        ns = last['numpy_rng']
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
        torch.set_rng_state(last['torch_rng'])
        rng.set_state(last['sampler_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(last['device_rng'], device)
        record = last['epoch_record']
        if missing is not None:
            save_json(missing, record)
        del last
    print(json.dumps({'admitted': True, 'fingerprint': fingerprint, 'sources': sources, 'start_epoch': start}), flush=True)

    def recheck_admission():
        # Re-read attestations and deployment before advancing the recovery point.
        current, _ = quality.admission(review_path, task, val)
        if current != review:
            raise RuntimeError('Quality contract changed during this run')
        hashes = {folder: hashlib.sha256() for folder in sources}
        for rows in (train, val):
            for row in rows:
                for role in ('input', 'target', 'mask'):
                    if row[role] is not None:
                        path = ml_path(Path(row[role]))
                        hashes[row['directory']].update(hashlib.sha256(path.read_bytes()).digest())
        for folder, identity in sources.items():
            if hashes[folder].hexdigest() != identity['ordered_files_sha256']:
                raise RuntimeError(f'Pair contents changed during this run: {folder}')
            if base.file_sha256(ml_path(ML / folder / 'manifest.json')) != identity['manifest_sha256']:
                raise RuntimeError(f'Manifest changed during this run: {folder}')

    for epoch in range(start + 1, args.epochs + 1):
        t = time.monotonic()
        model.train()
        loss_sum = 0.
        for batch in loader:
            x, y, m, positive = (v.to(device, non_blocking=True) for v in batch)
            opt.zero_grad(set_to_none=True)
            pred = model(torch.cat([x, m], 1) if args.in_ch == 4 else x)
            loss = objective.anti_shrinkage_loss(pred, y, x, m, in_ch=args.in_ch,
                act_thr=args.act_thr_u8/255., w_mag=args.w_mag, w_cos=args.w_cos, w_neg=args.w_neg,
                w_bg=args.w_bg, darken_only_penalty=args.darken_only_penalty, is_positive=positive)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            ema.update(model)
            loss_sum += loss.item()
        schedule.step()
        metrics = objective.evaluate_val(ema.ema, device, val, args.native_size, args.in_ch,
                                         args.act_thr_u8 / 255., max_eval=None, seed=args.seed, expected=task)
        recheck_admission()
        metrics['target_thresholds'] = review['plan']['thresholds']
        metrics['quality_review'] = quality.review_epoch(metrics, review, baseline)
        score = metrics['selection_score']
        research_min, best = select_epoch(epoch, metrics, research_min, best)
        if best is not None and best['epoch'] == epoch:
            # Only a qualified EMA belongs in the atomic recovery point as best.
            best.update(model={k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}, fingerprint=fingerprint)
        ns = np.random.get_state()
        ema_weights = ema.ema.state_dict()
        record = dict(epoch=epoch, fingerprint=fingerprint, metrics=metrics, ema_sha256=ema_digest(ema_weights),
                      seconds=time.monotonic()-t, loss=loss_sum/len(loader))
        if not math.isfinite(record['loss']):
            raise RuntimeError('Nonfinite epoch loss')
        state = dict(fingerprint=fingerprint, epoch=epoch, epoch_record=record, research_min=research_min,
                     best=best, model=model.state_dict(),
                     ema=ema_weights, ema_updates=ema.updates, optimizer=opt.state_dict(),
                     scheduler=schedule.state_dict(), python_rng=random.getstate(),
                     numpy_rng=(ns[0], ns[1].tolist(), *ns[2:]), torch_rng=torch.get_rng_state(),
                     sampler_rng=rng.get_state(), device_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
        atomic(ckpt / 'last.pt', lambda f: torch.save(state, f), rolling=True)
        save_json(run / f'epoch-{epoch:04d}.json', record)
        print(f'epoch={epoch} loss={loss_sum/len(loader):.6f} score={score:.6f} '
              f"quality_passed={metrics['quality_review']['passed']}", flush=True)
        if args.stop_after == epoch and epoch < args.epochs:
            return
    recheck_admission()
    if start < args.epochs and check_epoch_records(run, state, review, baseline) is not None:
        raise RuntimeError('Missing final epoch record')
    # Preserve the last EMA separately even when no epoch qualified as best.
    final = dict(epoch=args.epochs, model=ema.ema.state_dict(), fingerprint=fingerprint,
                 quality_passed=record['metrics']['quality_review']['passed'], publishable=False)
    atomic(ckpt / 'final.pt', lambda f: torch.save(final, f))
    result = dict(published=False, publishable=False, fingerprint=fingerprint, research_min=research_min,
                  final_epoch=args.epochs, final_sha256=base.file_sha256(ckpt / 'final.pt'),
                  final_quality_passed=final['quality_passed'], quality_passed=best is not None)
    if best is None:
        save_json(run / 'evaluation.json', dict(result, state='quality_not_met_research_only',
                  best_epoch=None, best_sha256=None, evaluation=None))
        print('No qualified epoch; research only, no publishable weights', flush=True)
        return
    model.load_state_dict(best['model'], strict=True)
    atomic(ckpt / 'best.pt', lambda f: torch.save(best, f))
    comparison_sheets(model, device, val, args, run)
    save_json(run / 'evaluation.json', dict(result, state='candidate_only',
              best_epoch=best['epoch'], best_sha256=base.file_sha256(ckpt / 'best.pt'), evaluation=best['metrics']))


if __name__ == '__main__':
    main()
