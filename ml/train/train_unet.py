#!/usr/bin/env python3
"""Train a light U-Net student to reproduce 图灵精修 output for one preset.

Data: data/pairs/<preset>/{input,target}/xxxxx.png (+ ../masks/xxxxx.png), produced by tools/gen_pairs_gpu.py.
Loss: L1(pred, target) weighted by (0.3 + 0.7·skin_mask)  +  λ·(1−SSIM)  computed on RGB image crops.
Augment: random 384×384 crops, h-flip. Validation: frozen disjoint image IDs, PSNR/SSIM vs target.

Run (GPU 1 = RTX 3080 20 GB):
    CUDA_VISIBLE_DEVICES=1 /home/choco/venv/bin/python train/train_unet.py --preset textured \
        --pairs data/pairs --out runs/textured --epochs 40 --batch 16 --lr 3e-4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from unet import LightUNet, count_params  # noqa: E402

import cv2
cv2.setNumThreads(2)


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

def finite_probability(value):
    result = finite_nonnegative(value)
    if result > 1:
        raise argparse.ArgumentTypeError('probability must be between 0 and 1')
    return result


def crop_origin(source, target, crop, effect_prob=0.0, effect_threshold=1.0/255.0, rng=random):
    """Select a changed pixel, then a legal origin placing it in central ~50%.

    Near canvas boundaries exact central placement may be impossible; use the
    nearest legal origin that still includes the chosen pixel. Empty masks use
    the original uniform sampler, never source-only heuristics.
    """
    h, w = source.shape[:2]
    if h < crop or w < crop: raise ValueError('pad images before choosing crop origin')
    if effect_prob > 0 and rng.random() < effect_prob:
        changed = np.max(np.abs(target.astype(np.float32)-source.astype(np.float32)), axis=2)/255.0 > effect_threshold
        pixels = np.argwhere(changed)
        if len(pixels):
            py, px = pixels[rng.randrange(len(pixels))]
            def origin(pixel, length):
                central_lo, central_hi = crop//4, max(crop//4, (3*crop)//4-1)
                low = max(0, int(pixel)-central_hi)
                high = min(length-crop, int(pixel)-central_lo)
                if low <= high: return rng.randint(low, high)
                return min(max(int(pixel)-crop//2, 0), length-crop)
            return origin(py,h), origin(px,w)
    return (rng.randint(0,h-crop) if h > crop else 0,
            rng.randint(0,w-crop) if w > crop else 0)


def selection_score(metrics, metric):
    """None means no qualified effect measurement; never save it as best."""
    key = 'psnr' if metric == 'psnr' else 'effect_mae'
    if metric not in ('psnr','effect_mae'): raise ValueError('unsupported checkpoint metric')
    value = metrics.get(key)
    return float(value) if value is not None and math.isfinite(value) else None


def score_improved(score, best_score, metric):
    if score is None or not math.isfinite(score): return False
    if best_score is None: return True
    return score > best_score if metric == 'psnr' else score < best_score


class PairDataset(Dataset):
    def __init__(self, pairs_dir: Path, preset: str, file_list: list[str], crop: int = 384, train: bool = True,
                 use_masks: bool = True, effect_crop_prob: float = 0.0, effect_crop_threshold: float = 1.0/255.0):
        self.in_dir = pairs_dir / preset / 'input'
        self.tg_dir = pairs_dir / preset / 'target'
        self.mk_dir = pairs_dir / 'masks'
        self.files = file_list
        self.crop = crop
        self.train = train
        self.effect_crop_prob = finite_probability(effect_crop_prob)
        self.effect_crop_threshold = finite_nonnegative(effect_crop_threshold)
        self.use_masks = use_masks and self.mk_dir.exists()

    def __len__(self):
        return len(self.files)

    def _load(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f'cannot read {path}')
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        f = self.files[i]
        x = self._load(self.in_dir / f'{f}.png')
        y = self._load(self.tg_dir / f'{f}.png')
        m = self._load(self.mk_dir / f'{f}.png')[..., 0] if self.use_masks else np.full(x.shape[:2], 255, np.uint8)
        if x.shape != y.shape or x.shape[:2] != m.shape:
            raise ValueError(f'pair/mask shape mismatch: {f}')
        c = self.crop
        if min(x.shape[:2]) < c:
            ph, pw = max(0, c-x.shape[0]), max(0, c-x.shape[1])
            x = cv2.copyMakeBorder(x, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            y = cv2.copyMakeBorder(y, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            m = cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        H, W = x.shape[:2]
        if self.train:
            y0, x0 = crop_origin(x, y, c, self.effect_crop_prob, self.effect_crop_threshold)
        else:
            y0, x0 = (H - c) // 2, (W - c) // 2
        x = x[y0:y0 + c, x0:x0 + c]; y = y[y0:y0 + c, x0:x0 + c]; m = m[y0:y0 + c, x0:x0 + c]
        if self.train and random.random() < 0.5:
            x, y, m = x[:, ::-1], y[:, ::-1], m[:, ::-1]
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
        return to_t(x).permute(2, 0, 1) / 255.0, to_t(y).permute(2, 0, 1) / 255.0, to_t(m)[None] / 255.0


def list_pairs(pairs_dir: Path, preset: str, source_groups: dict | None = None) -> list[str]:
    """Validate completed schema-2 commits once, before constructing the dataset.

    Legacy directories are diagnostic-only and retain the old filename-intersection
    behavior. Uncommitted schema-2 PNGs are deliberately invisible. A corrupted
    *complete* commit fails closed instead of silently shrinking a frozen dataset.
    """
    pairs_dir = Path(pairs_dir)
    manifest_path = pairs_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if manifest.get('schema') != 2:
        if source_groups is not None:
            raise ValueError('group split requires schema-2 verified commits')
        if manifest.get('schema') is not None:
            raise ValueError(f'unsupported pair manifest schema: {manifest["schema"]}')
        warnings.warn('LEGACY DIAGNOSTIC ONLY: uncommitted pairs have no verified teacher/artifact provenance',
                      RuntimeWarning, stacklevel=2)
        ins = {p.stem for p in (pairs_dir / preset / 'input').glob('*.png')}
        tgs = {p.stem for p in (pairs_dir / preset / 'target').glob('*.png')}
        return sorted(ins & tgs)
    teacher = manifest.get('teachers', {}).get(preset)
    if not isinstance(teacher, dict) or not teacher.get('signature') or 'contract' not in teacher:
        raise ValueError(f'manifest has no teacher contract for preset {preset}')
    # Same canonical serialization used by the generator digest().
    signature = hashlib.sha256(json.dumps(teacher['contract'], sort_keys=True,
                               separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if teacher['signature'] != signature:
        raise ValueError(f'manifest teacher contract/signature mismatch for {preset}')
    root = pairs_dir.resolve()
    ids = []
    for commit_path in sorted((pairs_dir / 'commits').glob('*.json')):
        record = json.loads(commit_path.read_text())
        if record.get('status') != 'complete':
            continue
        key = commit_path.stem
        if (record.get('schema') != 2 or
                record.get('teacher_signatures', {}).get(preset) != signature):
            raise ValueError(f'complete commit teacher signature/schema mismatch: {key}/{preset}')
        source_hash = record.get('source_sha256', '')
        if (not isinstance(source_hash, str) or len(source_hash) != 64 or
                any(c not in '0123456789abcdef' for c in source_hash)):
            raise ValueError(f'complete commit missing/invalid source hash: {key}')
        required = [f'{preset}/input/{key}.png', f'{preset}/target/{key}.png', f'masks/{key}.png']
        artifacts = record.get('artifacts', {})
        for rel in required:
            artifact = pairs_dir / rel
            if (root not in artifact.resolve().parents or artifact.is_symlink() or
                    not artifact.is_file() or not isinstance(artifacts.get(rel), str) or
                    file_sha(artifact) != artifacts[rel]):
                raise ValueError(f'complete commit artifact missing/hash mismatch: {key}: {rel}')
        if source_groups is not None:
            group = record.get('source_group_id')
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f'complete commit missing/nonempty source_group_id: {key}')
            source_groups[key] = group
        ids.append(key)
    return ids


# ---------------------------------------------------------------------------------------------
# Losses / metrics
# ---------------------------------------------------------------------------------------------

def ssim_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """RGB local SSIM, valid 11x11 Gaussian window (sigma=1.5), data_range=1.

    Return one score per image. Compute statistics in FP32 even under autocast.
    No RGB-to-gray conversion: color errors remain observable.
    """
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3:
        raise ValueError('SSIM requires matching NCHW RGB tensors')
    if min(pred.shape[-2:]) < 11:
        raise ValueError('SSIM requires spatial size >= 11')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        x, y = pred.float(), target.float()
        axis = torch.arange(11, device=x.device, dtype=torch.float32) - 5
        g = torch.exp(-(axis ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
        kernel = (g[:, None] * g[None, :])[None, None].expand(3, 1, 11, 11).contiguous()
        blur = lambda t: F.conv2d(t, kernel, groups=3)
        mx, my = blur(x), blur(y)
        vx = (blur(x*x) - mx*mx).clamp_min(0)
        vy = (blur(y*y) - my*my).clamp_min(0)
        cov = blur(x*y) - mx*my
        score = ((2*mx*my + 0.01**2) * (2*cov + 0.03**2)) / (
            (mx*mx + my*my + 0.01**2) * (vx + vy + 0.03**2))
        return score.mean((1, 2, 3))


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - ssim_per_image(pred, target).mean()


def finite_nonnegative(value):
    """Argparse validator shared by sparse-effect loss controls."""
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError('value must be finite and nonnegative') from error
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError('value must be finite and nonnegative')
    return result


def changed_mask(source, target, threshold=1.0 / 255.0):
    """One spatial mask per image: any RGB channel changed strictly above threshold."""
    return (target.float() - source.float()).abs().amax(dim=1, keepdim=True) > threshold


def weighted_retouch_l1(pred, target, source, skin_mask, effect_weight=0.0,
                        effect_threshold=1.0 / 255.0):
    """Normalize by the actual weighted RGB mass, separately for each image.

    w = (0.3 + 0.7*skin) * (1 + effect_weight*changed_mask).
    The 1-channel weight broadcasts over all three RGB channels. Multiplication
    by 3 in the denominator prevents channel-count dependent loss magnitudes.
    """
    if (not math.isfinite(effect_weight) or effect_weight < 0 or
            not math.isfinite(effect_threshold) or effect_threshold < 0):
        raise ValueError('effect weight and threshold must be finite and nonnegative')
    if pred.shape != target.shape or source.shape != target.shape or target.ndim != 4 or target.shape[1] != 3:
        raise ValueError('expected matching RGB NCHW prediction/source/target')
    if skin_mask.shape != target.shape[:1] + (1,) + target.shape[2:]:
        raise ValueError('skin mask must be N1HW')
    weights = (0.3 + 0.7 * skin_mask.float()) * (
        1.0 + effect_weight * changed_mask(source, target, effect_threshold).float())
    per_image = ((pred.float() - target.float()).abs() * weights).sum((1, 2, 3)) / (
        weights.sum((1, 2, 3)) * 3)
    return per_image.mean()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-10 else 10 * math.log10(1.0 / mse)


def ssim_np(a: np.ndarray, b: np.ndarray) -> float:
    """Same RGB/local/valid convention as training, evaluated on CPU."""
    x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)[None])).float()
    y = torch.from_numpy(np.ascontiguousarray(b.transpose(2, 0, 1)[None])).float()
    return float(ssim_per_image(x, y)[0])


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def teacher_identity(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f'teacher manifest missing: {path}; generate/version pairs first')
    # Reject malformed/truncated manifests before persisting a contract.
    json.loads(path.read_text())
    return {'manifest': str(path.resolve()), 'sha256': file_sha(path)}


def prepare_contract(out: Path, pairs: Path, preset: str, files: list[str],
                     val_count: int, max_train: int, seed: int, teacher: dict,
                     crop: int, sampling: dict | None = None, source_groups: dict | None = None) -> dict:
    """Freeze IDs once; later additions never silently alter train/validation sets."""
    if source_groups is not None:
        if any(not isinstance(source_groups.get(key), str) or not source_groups[key].strip() for key in files):
            raise ValueError('group split requires a nonempty source_group_id for each verified pair')
    path = out / 'split.json'
    if path.exists():
        contract = json.loads(path.read_text())
        frozen_groups = contract.get('source_groups')
        if (frozen_groups is None) != (source_groups is None):
            raise ValueError('group split mode differs from frozen split')
        if frozen_groups is not None:
            if contract.get('source_groups_sha256') != contract_sha(frozen_groups):
                raise ValueError('frozen source group signature mismatch')
            if any(source_groups.get(key) != value for key, value in frozen_groups.items()):
                raise ValueError('source group mapping changed from frozen split')
        if contract.get('sampling') != sampling:
            raise ValueError('crop sampling differs from frozen split contract')
        if contract['teacher'] != teacher:
            raise ValueError('teacher manifest changed; use a new versioned run/pairs directory')
        if contract['preset'] != preset or contract['pairs'] != str(pairs.resolve()) or contract['crop'] != crop:
            raise ValueError('preset/pairs/crop differs from frozen split')
        if not set(contract['train'] + contract['val']).issubset(set(files)):
            raise ValueError('frozen split references missing pairs')
    else:
        if len(set(files)) < 2 or val_count < 1:
            raise ValueError('need >= 2 complete pairs and >= 1 validation image')
        ids = sorted(set(files))
        if source_groups is None:
            random.Random(seed).shuffle(ids)
            # Preserve the existing ungrouped split byte-for-byte.
            nv = min(val_count, max(1, len(ids)//5))
            val, train = ids[:nv], ids[nv:]
        else:
            grouped = {}
            for key in ids: grouped.setdefault(source_groups[key], []).append(key)
            group_ids = sorted(grouped); random.Random(seed).shuffle(group_ids)
            if len(group_ids) < 2:
                raise ValueError('group split needs at least two distinct source groups')
            # Choose the seeded group prefix whose image count is nearest val_count;
            # never split a group, and always retain at least one training group.
            totals, count = [], 0
            for group in group_ids[:-1]:
                count += len(grouped[group]); totals.append(count)
            stop = min(range(len(totals)), key=lambda i: abs(totals[i]-val_count)) + 1
            val = [key for group in group_ids[:stop] for key in grouped[group]]
            train = [key for group in group_ids[stop:] for key in grouped[group]]
        if max_train: train = train[:max_train]
        contract = {'schema_version': 1, 'preset': preset, 'pairs': str(pairs.resolve()),
                    'crop': crop, 'teacher': teacher, 'seed': seed, 'train': train, 'val': val,
                    'metrics': 'mean_per_image_psnr_rgb; local_ssim_rgb_11_sigma1.5_valid'}
    if sampling is not None: contract['sampling'] = sampling
    if source_groups is not None:
        selected = contract['train'] + contract['val']
        current_groups = {key: source_groups[key] for key in sorted(selected)}
        if 'source_groups' in contract and contract['source_groups'] != current_groups:
            raise ValueError('frozen source group membership mismatch')
        train_groups = {current_groups[key] for key in contract['train']}
        val_groups = {current_groups[key] for key in contract['val']}
        if train_groups & val_groups:
            raise ValueError('source group leakage across train/validation')
        contract['source_groups'] = current_groups
        contract['source_groups_sha256'] = contract_sha(current_groups)
    if not contract['train'] or not contract['val'] or set(contract['train']) & set(contract['val']):
        raise ValueError('invalid frozen split: empty partition or train/val overlap')
    out.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(contract, indent=2)); tmp.replace(path)
    return contract


def contract_sha(contract: dict) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify_checkpoint_contract(checkpoint: dict, contract: dict):
    if checkpoint.get('contract_sha256') != contract_sha(contract):
        raise ValueError('checkpoint has missing/different teacher or split contract; legacy checkpoints require separate re-evaluation')


def warmstart_contract(checkpoint, source_path, out, pairs, preset, teacher, crop,
                       base, residual_scale, verified_ids, source_groups=None, sampling=None):
    """Validate a completed source run, retaining its exact split but new crop/sampling.

    Only --init-from uses this path. Nothing restores optimizer, scheduler, scaler,
    epoch, step or best scores. The external teacher must still be identical.
    """
    from export_unet import validate_checkpoint
    identity = validate_checkpoint(checkpoint)
    old = checkpoint['contract']
    source_path, out = Path(source_path).resolve(), Path(out).resolve()
    source_run = source_path.parent.parent if source_path.parent.name == 'ckpt' else source_path.parent
    if out == source_run or out == source_path.parent or (out.exists() and any(out.iterdir())):
        raise ValueError('init-from requires a new empty output directory, never the source/resume run')
    if old['preset'] != preset or old['teacher'] != teacher:
        raise ValueError('init-from preset/teacher must match source checkpoint')
    if Path(old['pairs']).resolve() != Path(pairs).resolve():
        raise ValueError('init-from pairs path must match the source data version')
    architecture = identity['architecture']
    if architecture['base'] != base or architecture['residual_scale'] != residual_scale:
        raise ValueError('init-from architecture must exactly match source checkpoint')
    if not set(old['train'] + old['val']).issubset(verified_ids):
        raise ValueError('init-from source split contains missing/uncommitted IDs')
    if old.get('source_groups'):
        if source_groups is None or any(source_groups.get(k) != g for k,g in old['source_groups'].items()):
            raise ValueError('init-from source group mapping changed')
    elif source_groups is not None:
        raise ValueError('init-from cannot introduce/change source grouping of the existing split')
    # Copy JSON values to avoid mutating the source checkpoint contract.
    contract = json.loads(json.dumps(old))
    contract['crop'] = crop
    if sampling is None: contract.pop('sampling', None)
    else: contract['sampling'] = sampling
    provenance = {'source_checkpoint': str(source_path), 'source_checkpoint_sha256': file_sha(source_path),
                  'source_contract_sha256': checkpoint['contract_sha256'],
                  'new_contract_sha256': contract_sha(contract), 'teacher': teacher,
                  'architecture': architecture, 'source_epoch': checkpoint['epoch'], 'source_step': checkpoint['step'],
                  'mode': 'weights-only; optimizer/scaler/epoch/step/best reset',
                  'preserved_train_ids': old['train'], 'preserved_val_ids': old['val'],
                  'source_groups_sha256': old.get('source_groups_sha256')}
    return contract, provenance


def select_device(requested: str, expected_gpu: str):
    if requested == 'cpu':
        return torch.device('cpu'), {'device': 'cpu', 'amp': False}
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; use --device cpu explicitly for CPU fixtures')
    dev = torch.device(requested)
    if dev.type != 'cuda': raise ValueError('device must be cpu or cuda[:ordinal]')
    index = dev.index if dev.index is not None else 0
    props = torch.cuda.get_device_properties(index)
    if expected_gpu.casefold() not in props.name.casefold():
        raise ValueError(f'GPU mismatch: expected {expected_gpu}, got {props.name}; set CUDA_VISIBLE_DEVICES to the intended GPU')
    identity = {'device': f'cuda:{index}', 'name': props.name, 'uuid': str(getattr(props, 'uuid', 'unavailable')),
                'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>'),
                'device_order': os.environ.get('CUDA_DEVICE_ORDER', '<unset>')}
    return torch.device(f'cuda:{index}'), identity


@torch.no_grad()
def evaluate_loader(model, loader, device, amp=False, effect_threshold=1.0 / 255.0):
    """Compute prediction and identity on exactly the same images, with identical averaging."""
    was_training = model.training
    model.eval(); rows = []
    effect_error, identity_effect_error, effect_pixels = 0.0, 0.0, 0
    try:
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
                pred = model(x)
            pred = pred.float().clamp(0, 1)
            changed = changed_mask(x, y, effect_threshold)
            effect_error += float(((pred - y.float()).abs() * changed).sum())
            identity_effect_error += float(((x.float() - y.float()).abs() * changed).sum())
            effect_pixels += int(changed.sum())
            scores = ssim_per_image(pred, y).cpu().tolist()
            baseline_scores = ssim_per_image(x, y).cpu().tolist()
            pn = pred.cpu().numpy().transpose(0, 2, 3, 1)
            xn = x.cpu().numpy().transpose(0, 2, 3, 1)
            yn = y.cpu().numpy().transpose(0, 2, 3, 1)
            for i, (a, source, target) in enumerate(zip(pn, xn, yn)):
                rows.append({'psnr': psnr(a, target), 'identity_psnr': psnr(source, target),
                             'ssim': scores[i], 'identity_ssim': baseline_scores[i],
                             'l1': float(np.abs(a-target).mean())})
    finally:
        model.train(was_training)
    if not rows: raise ValueError('empty validation loader')
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    result['rows'] = rows
    # Pool only changed pixels across validation images; no-effect images do not
    # dilute MAE. None explicitly means no qualifying changed pixel exists.
    result['effect_pixels'] = effect_pixels
    result['effect_threshold'] = effect_threshold
    result['effect_mae'] = effect_error / (3 * effect_pixels) if effect_pixels else None
    result['identity_effect_mae'] = identity_effect_error / (3 * effect_pixels) if effect_pixels else None
    return result


# ---------------------------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='data/pairs')
    ap.add_argument('--preset', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop', type=int, default=384)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-min-frac', type=float, default=0.05)
    ap.add_argument('--warmup-epochs', type=float, default=1.0)
    ap.add_argument('--w-ssim', type=float, default=0.2)
    ap.add_argument('--effect-weight', type=finite_nonnegative, default=0.0,
                    help='extra L1 weight for target-changed pixels (0 preserves old loss)')
    ap.add_argument('--effect-threshold', type=finite_nonnegative, default=1.0 / 255.0,
                    help='strict max RGB target-input change threshold, range units [0,1]')
    ap.add_argument('--effect-crop-prob', type=finite_probability, default=0.0,
                    help='probability of training crop centered near a target-changed pixel')
    ap.add_argument('--effect-crop-threshold', type=finite_nonnegative, default=1.0 / 255.0)
    ap.add_argument('--checkpoint-metric', choices=['psnr', 'effect_mae'], default='psnr',
                    help='best.pt selection: maximize PSNR or minimize pooled effect MAE')
    ap.add_argument('--base', type=int, default=32)
    ap.add_argument('--residual-scale', type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--val-count', type=int, default=200)
    ap.add_argument('--group-split', action='store_true', help='keep verified source_group_id crops in the same partition')
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--save-every', type=int, default=2)
    initialization = ap.add_mutually_exclusive_group()
    initialization.add_argument('--resume', default='')
    initialization.add_argument('--init-from', default='', help='weights-only warm start into a new output; preserve teacher and source split')
    ap.add_argument('--max-train', type=int, default=0)
    ap.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--device', default='cuda', help='cuda[:ordinal], or explicitly cpu for tests')
    ap.add_argument('--expected-gpu', default='RTX 3080')
    ap.add_argument('--teacher-manifest', default='', help='default: <pairs>/manifest.json')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev, device_record = select_device(args.device, args.expected_gpu)
    args.amp = args.amp and dev.type == 'cuda'
    out = Path(args.out)
    pairs_dir = Path(args.pairs)
    teacher_path = Path(args.teacher_manifest) if args.teacher_manifest else pairs_dir / 'manifest.json'
    teacher = teacher_identity(teacher_path)
    sampling = ({'kind': 'changed_pixel_central50', 'probability': args.effect_crop_prob,
                 'threshold': args.effect_crop_threshold} if args.effect_crop_prob > 0 else None)
    init_checkpoint = None
    init_provenance = None
    if args.init_from:
        init_path = Path(args.init_from).resolve()
        init_checkpoint = torch.load(init_path, map_location='cpu', weights_only=False)
        # Preserve the source's grouping automatically; --group-split cannot add
        # a new grouping policy while claiming to retain the source partition.
        needs_groups = bool(init_checkpoint.get('contract', {}).get('source_groups')) or args.group_split
        source_groups = {} if needs_groups else None
        verified_ids = list_pairs(pairs_dir, args.preset, source_groups=source_groups)
        contract, init_provenance = warmstart_contract(init_checkpoint, init_path, out, pairs_dir,
            args.preset, teacher, args.crop, args.base, args.residual_scale, verified_ids,
            source_groups=source_groups, sampling=sampling)
        args.init_from = str(init_path)
        args.init_from_sha256 = init_provenance['source_checkpoint_sha256']
        out.mkdir(parents=True, exist_ok=True)
        (out / 'split.json').write_text(json.dumps(contract, indent=2))
        (out / 'warmstart.json').write_text(json.dumps(init_provenance, indent=2))
    else:
        source_groups = {} if args.group_split else None
        verified_ids = list_pairs(pairs_dir, args.preset, source_groups=source_groups)
        contract = prepare_contract(out, pairs_dir, args.preset, verified_ids,
                                    args.val_count, args.max_train, args.seed, teacher, args.crop,
                                    sampling=sampling, source_groups=source_groups)
    files, val_files = contract['train'], contract['val']
    (out / 'ckpt').mkdir(exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(out / 'tb'))
    print(f'preset={args.preset} train={len(files)} val={len(val_files)} device={json.dumps(device_record)} amp={args.amp}', flush=True)
    print(f'frozen split={contract_sha(contract)} teacher={teacher["sha256"]}', flush=True)
    pair_schema = json.loads((pairs_dir / 'manifest.json').read_text()).get('schema') if (pairs_dir / 'manifest.json').is_file() else None
    print('data provenance: verified schema-2 complete commits' if pair_schema == 2 else 'LEGACY DIAGNOSTIC ONLY: no verified pair provenance', flush=True)

    train_ds = PairDataset(pairs_dir, args.preset, files, args.crop, train=True,
                           effect_crop_prob=args.effect_crop_prob, effect_crop_threshold=args.effect_crop_threshold)
    val_ds = PairDataset(pairs_dir, args.preset, val_files, args.crop, train=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True,
                          drop_last=False, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    net = LightUNet(base=args.base, residual_scale=args.residual_scale).to(dev)
    print(f'params: {count_params(net)/1e6:.2f} M', flush=True)
    if init_checkpoint is not None:
        net.load_state_dict(init_checkpoint['model'], strict=True)
        if any(not torch.isfinite(v).all() for v in net.state_dict().values()):
            raise ValueError('init-from contains nonfinite model weights')
        print(f'weights-only init from {args.init_from} sha={args.init_from_sha256}; optimizer/step/best reset', flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99))
    total_steps = args.epochs * len(train_dl)
    warm = int(args.warmup_epochs * len(train_dl))

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        p = (step - warm) / max(1, total_steps - warm)
        return args.lr * (args.lr_min_frac + (1 - args.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * p)))

    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    start_epoch, step, best = 0, 0, -1.0  # best always means maximum PSNR (legacy compatibility)
    best_score = None
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        verify_checkpoint_contract(ck, contract)
        if ck.get('selection_metric', 'psnr') != args.checkpoint_metric:
            raise ValueError('checkpoint selection metric changed; use a new run')
        best_score = ck.get('best_score', ck.get('best', -1.0) if args.checkpoint_metric == 'psnr' else None)
        net.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler'])
        start_epoch, step, best = ck['epoch'], ck['step'], ck.get('best', -1.0)
        print(f'resumed from {args.resume} at epoch {start_epoch}', flush=True)

    def save(path, epoch):
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=epoch, step=step,
                        best=best, best_psnr=best, best_score=best_score, selection_metric=args.checkpoint_metric,
                        args=vars(args), contract=contract, contract_sha256=contract_sha(contract),
                        device_record=device_record), path)

    baseline = evaluate_loader(torch.nn.Identity().to(dev), val_dl, dev, amp=False, effect_threshold=args.effect_threshold)
    base_psnr = baseline['identity_psnr']
    if args.checkpoint_metric == 'effect_mae' and baseline['effect_pixels'] == 0:
        raise ValueError('effect_mae checkpoint selection requires changed validation pixels')
    print(f'checkpoint selection={args.checkpoint_metric}; sampling={sampling}', flush=True)
    print(f'baseline (identity) full-val mean per-image PSNR = {base_psnr:.2f} dB', flush=True)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        if teacher_identity(teacher_path) != teacher:
            raise ValueError('teacher manifest changed during run; refusing mixed-version continuation')
        net.train()
        running = {'l1': 0.0, 'ssim': 0.0, 'n': 0}
        for x, y, m in train_dl:
            for g in opt.param_groups:
                g['lr'] = lr_at(step)
            x, y, m = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, enabled=args.amp):
                p = net(x)
                l1 = weighted_retouch_l1(p, y, x, m, args.effect_weight, args.effect_threshold)
                loss = l1 + args.w_ssim * ssim_loss(p, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            running['l1'] += float(l1.detach()); running['ssim'] += float((loss-l1).detach()); running['n'] += 1
            step += 1
            if step % args.log_every == 0:
                writer.add_scalar('train/l1', running['l1'] / running['n'], step)
                writer.add_scalar('train/loss_ssim_part', running['ssim'] / running['n'], step)
                writer.add_scalar('lr', lr_at(step), step)
                running = {'l1': 0.0, 'ssim': 0.0, 'n': 0}
        el = time.time() - t0
        metrics = evaluate_loader(net, val_dl, dev, args.amp, effect_threshold=args.effect_threshold)
        vp, vs, vl1 = metrics['psnr'], metrics['ssim'], metrics['l1']
        base_psnr = metrics['identity_psnr']
        (out / 'validation.json').write_text(json.dumps({'ids': val_files, **metrics}, indent=2))
        if metrics['effect_mae'] is not None:
            writer.add_scalar('val/effect_mae', metrics['effect_mae'], epoch)
            writer.add_scalar('val/identity_effect_mae', metrics['identity_effect_mae'], epoch)
            print(f'effect pixels={metrics["effect_pixels"]} MAE={metrics["effect_mae"]*255:.3f}/255 '
                  f'identity={metrics["identity_effect_mae"]*255:.3f}/255 threshold={args.effect_threshold:.6g}', flush=True)
        else:
            print('effect pixels=0; effect MAE undefined (no target change above threshold)', flush=True)
        writer.add_scalar('val/psnr', vp, epoch); writer.add_scalar('val/ssim', vs, epoch); writer.add_scalar('val/l1', vl1, epoch)
        print(f'epoch {epoch+1}/{args.epochs}  val PSNR {vp:.2f} dB (identity {base_psnr:.2f})  SSIM {vs:.4f}  L1 {vl1*255:.2f}/255  '
              f'[{el/60:.1f} min]', flush=True)
        best = max(best, vp)  # retain PSNR meaning regardless of selected best.pt criterion
        score = selection_score(metrics, args.checkpoint_metric)
        if score_improved(score, best_score, args.checkpoint_metric):
            best_score = score
            print(f'new best.pt: {args.checkpoint_metric}={best_score:.8g}', flush=True)
            save(out / 'ckpt' / 'best.pt', epoch + 1)
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            save(out / 'ckpt' / 'last.pt', epoch + 1)
    save(out / 'ckpt' / 'last.pt', args.epochs)
    (out / 'train_summary.json').write_text(json.dumps(dict(args=vars(args), best_psnr=best, best_score=best_score, selection_metric=args.checkpoint_metric,
                                                             identity_psnr=base_psnr,
                                                             train_n=len(files), val_n=len(val_files), contract=contract,
                                                             contract_sha256=contract_sha(contract), device=device_record), indent=1))
    print(f'done. max observed val PSNR {best:.2f} dB (identity {base_psnr:.2f}); '
          f'best.pt selected by {args.checkpoint_metric}={best_score}. ckpt in {out}/ckpt', flush=True)


if __name__ == '__main__':
    main()
