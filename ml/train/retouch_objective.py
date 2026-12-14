"""M06/M08 objectives for RetouchUNetV2, independent of the running trainer.

The v2 signature advertised 0.18/0.12, but its return expression used 0.020/0.030.
These effective weights are the defaults here. Log both overrides with the run.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw


_WEAK_PIXELS = 16  # Historical support cutoff, never a class label.
# Two normalized uint8 values can differ by less than their exact delta by one ULP.
_RGB_EPS = float(np.finfo(np.float32).eps)


def _rgb_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / (3 * weights.sum().clamp_min(1))


def _image_mean(values: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    return (values * selected).sum() / selected.sum().clamp_min(1)


def anti_shrinkage_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    source: torch.Tensor,
    mask: torch.Tensor,
    in_ch: int = 4,
    act_thr: float = 3.0 / 255.0,
    w_act: float = 0.55,
    w_mag: float = 0.020,
    w_cos: float = 0.030,
    w_bg: float = 0.65,
    w_grad: float = 0.08,
    w_neg: float = 0.90,
    darken_only_penalty: float = 0.0,
    *,
    is_positive: torch.Tensor,
) -> torch.Tensor:
    """Return a scalar for NCHW RGB. is_positive is a required bool vector [B].

    Weak positive crops keep their pixel and edge supervision. Only explicit
    negatives get the identity penalty, even when a pair contains label noise.
    """
    if not isinstance(is_positive, torch.Tensor) or is_positive.dtype != torch.bool:
        raise TypeError("is_positive must be a bool Tensor")
    if pred.ndim != 4 or pred.shape[1] != 3 or pred.shape != target.shape or pred.shape != source.shape:
        raise ValueError("pred, target and source must have matching [B,3,H,W] shapes")
    if is_positive.shape != (pred.shape[0],):
        raise ValueError("is_positive must have shape [B]")
    if not math.isfinite(act_thr) or act_thr <= 0:
        raise ValueError("act_thr must be positive and finite")
    if in_ch not in (3, 4) or (in_ch == 4 and mask.shape != pred[:, :1].shape):
        raise ValueError("expected RGB or RGB with a [B,1,H,W] mask")

    positive = is_positive.to(device=pred.device)
    valid = mask > 0 if in_ch == 4 else torch.ones_like(pred[:, :1], dtype=torch.bool)
    target = torch.where(positive[:, None, None, None], target, source)
    dt, ds = target - source, pred - source
    delta = dt.abs().amax(dim=1, keepdim=True)
    active = valid & (delta >= act_thr - _RGB_EPS) & positive[:, None, None, None]
    inactive = valid & ~active
    err = (pred - target).abs()
    weights = active * (1 + 4 * (delta / 0.12).clamp_max(2.5))
    loss_act = _rgb_mean(err, weights)
    loss_bg = _rgb_mean(err, inactive)
    loss_bg_sq = _rgb_mean(ds.square(), inactive)

    dims = (1, 2, 3)
    strong = active.sum(dims) >= _WEAK_PIXELS
    dt_a, ds_a = dt * active, ds * active
    nt = (dt_a.square().sum(dims) + 1e-8).sqrt()
    ns = (ds_a.square().sum(dims) + 1e-8).sqrt()
    supported = strong & (nt > 1e-3)
    loss_mag = _image_mean((ns - nt).abs() / (nt + 1e-4), supported)
    loss_cos = _image_mean(1 - (ds_a * dt_a).sum(dims) / (ns * nt + 1e-8), supported)

    peak = (delta * valid).amax(dims, keepdim=True)
    peak_mask = valid & (delta >= 0.45 * peak)
    n_peak = peak_mask.sum(dims)
    loss_peak = _image_mean(
        (err * peak_mask).sum(dims) / (3 * n_peak.clamp_min(1)),
        strong & (peak.flatten() > 2 * act_thr) & (n_peak >= 4),
    )
    n_valid = valid.sum(dims)
    loss_neg = _image_mean(
        (ds.abs() * valid).sum(dims) / (3 * n_valid.clamp_min(1)),
        ~positive & (n_valid > 0),
    )

    vx = valid[..., 1:] & valid[..., :-1]
    vy = valid[..., 1:, :] & valid[..., :-1, :]
    loss_grad = 0.5 * (
        _rgb_mean((pred.diff(dim=3) - target.diff(dim=3)).abs(), vx)
        + _rgb_mean((pred.diff(dim=2) - target.diff(dim=2)).abs(), vy)
    )
    loss_lift = pred.new_zeros(())
    if darken_only_penalty > 0:
        dy = 0.299 * ds[:, 0:1] + 0.587 * ds[:, 1:2] + 0.114 * ds[:, 2:3]
        loss_lift = (dy.relu() * valid).sum() / valid.sum().clamp_min(1)

    return (
        w_act * loss_act + 0.40 * loss_peak + w_bg * loss_bg + 2.5 * loss_bg_sq
        + w_mag * loss_mag + w_cos * loss_cos + w_grad * loss_grad
        + w_neg * loss_neg + darken_only_penalty * loss_lift
    )


def _load_pair(rec: dict, size: int, in_ch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def read(field: str, mode: int) -> np.ndarray:
        image = cv2.imread(str(rec[field]), mode)
        if image is None:
            raise OSError(f"Cannot read {field}: {rec[field]}")
        if mode == cv2.IMREAD_COLOR:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return image

    if in_ch == 4 and not rec.get("mask"):
        raise ValueError("RGB+mask validation requires an explicit mask")
    src, tgt = read("input", cv2.IMREAD_COLOR), read("target", cv2.IMREAD_COLOR)
    if src.shape != tgt.shape or src.shape[:2] != (size, size):
        raise ValueError(f"Expected aligned native {size}x{size} validation pair: {rec['input']}")
    if in_ch == 4:
        mask = read("mask", cv2.IMREAD_GRAYSCALE)
        if mask.shape != src.shape[:2]:
            raise ValueError(f"Expected aligned native mask: {rec['mask']}")
        mask = mask.astype(np.float32) / 255.0
    else:
        mask = np.ones(src.shape[:2], dtype=np.float32)
    return src, tgt, mask


def _stratified(records: list[dict], limit: int, seed: int, size: int, in_ch: int) -> list[dict]:
    """Balance sources, labels within sources, then difficulty without using predictions."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for rec in records:
        groups[rec["source_id"], rec["is_positive"]].append(rec)

    buckets = defaultdict(list)
    for (source, pos), group in groups.items():
        # No annotation: rank the valid target change within this source/label.
        # Equal edits (e.g. identity negatives) stay in the same stratum.
        unlabelled = []
        for rec in group:
            if rec.get("difficulty") is None:
                src, tgt, mask = _load_pair(rec, size, in_ch)
                valid = mask > 0
                magnitude = float(np.abs(tgt[valid] - src[valid]).mean()) if valid.any() else 0.0
                unlabelled.append((magnitude, rec))
            else:
                buckets[source, pos, str(rec["difficulty"])].append(rec)
        if unlabelled:
            median = float(np.median([value for value, _ in unlabelled]))
            for value, rec in unlabelled:
                level = "lower" if value < median else "higher" if value > median else "median"
                buckets[source, pos, f"edit_{level}"].append(rec)

    keys = list(buckets)
    rng.shuffle(keys)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    by_source, by_class, by_label, by_stratum = Counter(), Counter(), Counter(), Counter()
    selected = []
    while len(selected) < limit:
        key = min(keys, key=lambda k: (by_source[k[0]], by_class[k[:2]], by_label[k[1]], by_stratum[k]))
        rec = buckets[key].pop()
        selected.append(dict(rec, difficulty=key[2]))
        by_source[key[0]] += 1
        by_class[key[:2]] += 1
        by_label[key[1]] += 1
        by_stratum[key] += 1
        if not buckets[key]:
            keys.remove(key)
    return selected


def _measure(src, tgt, raw, mask, positive: bool, act_thr: float) -> dict[str, Any]:
    valid = mask > 0
    pred = np.clip(raw, 0, 1)
    dt, ds = tgt - src, pred - src
    active = valid & positive & (np.abs(dt).max(axis=2) >= act_thr - _RGB_EPS)
    inactive = valid & ~active
    n_act, n_bg = int(active.sum()), int(inactive.sum())
    err = np.abs(pred - tgt) * 255.0
    baseline = np.abs(dt) * 255.0
    edit = np.abs(ds) * 255.0
    cos = ratio = None
    if n_act:
        t, p = dt[active].astype(np.float64).ravel(), ds[active].astype(np.float64).ravel()
        nt, ns = float(np.linalg.norm(t)), float(np.linalg.norm(p))
        ratio = ns / nt
        cos = float(np.clip(np.dot(t, p) / (nt * ns), -1, 1)) if ns else 0.0
    return {
        "positive": positive,
        "weak": positive and n_act < _WEAK_PIXELS,
        "active_pixels": n_act,
        "inactive_pixels": n_bg,
        "zero_mask_pixels": int(valid.size - n_act - n_bg),
        "cos": cos,
        "mag_ratio": ratio,
        "mae_act_u8": float(err[active].mean()) if n_act else None,
        "mae_inactive_u8": float(err[inactive].mean()) if n_bg else None,
        "mae_all_u8": float(err.mean()),
        "baseline_mae_act_u8": float(baseline[active].mean()) if n_act else None,
        "baseline_mae_inactive_u8": float(baseline[inactive].mean()) if n_bg else None,
        "baseline_mae_all_u8": float(baseline.mean()),
        "edit_all_u8": float(edit.mean()),
        "inactive_fp_u8": float(edit[inactive].mean()) if n_bg else None,
        "inactive_fp_p99_u8": float(np.percentile(edit[inactive].max(axis=1), 99)) if n_bg else None,
        "neg_fp_u8": float(edit.mean()) if not positive and n_bg else None,
        "zero_mask_max": float(np.abs(raw[~valid] - src[~valid]).max()) if not valid.all() else None,
    }


def _summary(rows: list[dict]) -> dict[str, Any]:
    pos = sum(r["positive"] for r in rows)
    result = {
        "val_n": len(rows), "val_pos": pos, "val_neg": len(rows) - pos,
        "val_weak_pos": sum(r["weak"] for r in rows),
        "val_active": sum(r["active_pixels"] > 0 for r in rows),
        "val_inactive": sum(r["inactive_pixels"] > 0 for r in rows),
        "negative_acceptance_blocked": not any(r["neg_fp_u8"] is not None for r in rows),
        "zero_mask_max": max((r["zero_mask_max"] for r in rows if r["zero_mask_max"] is not None), default=None),
    }
    for name in ("active_pixels", "inactive_pixels", "zero_mask_pixels"):
        result[name] = sum(r[name] for r in rows)
    for name in (
        "cos", "mag_ratio", "mae_act_u8", "mae_inactive_u8", "mae_all_u8",
        "baseline_mae_act_u8", "baseline_mae_inactive_u8", "baseline_mae_all_u8",
        "edit_all_u8", "inactive_fp_u8", "inactive_fp_p99_u8", "neg_fp_u8",
    ):
        values = [r[name] for r in rows if r[name] is not None]
        result[name] = math.fsum(values) / len(values) if values else None
    return result


def _grouped(rows: list[dict]) -> dict[str, Any]:
    return {
        **_summary(rows),
        "by_label": {
            "positive": _summary([r for r in rows if r["positive"]]),
            "negative": _summary([r for r in rows if not r["positive"]]),
            "weak_positive": _summary([r for r in rows if r["weak"]]),
        },
    }


def _contact_row(key: str, src, pred, tgt) -> Image.Image:
    tile, bar = 256, 20
    row = Image.new("RGB", (5 * tile, tile + bar), (18, 18, 22))
    draw = ImageDraw.Draw(row)
    for col, (label, pixels) in enumerate((
        (f"{key[:24]} orig", src), ("prediction", pred), ("target", tgt),
        ("prediction delta x6", np.abs(pred - src) * 6), ("target delta x6", np.abs(tgt - src) * 6),
    )):
        draw.text((col * tile + 4, 2), label)
        image = Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))
        row.paste(image.resize((tile, tile), Image.BILINEAR), (col * tile, bar))
    return row


_SOURCE_ALIASES = {'ppr10k': 'ppr', 'crhd3k': 'crhd', 'crhd-3k': 'crhd', 'easyportrait': 'ep'}


def group_identity(feature: str, group: str) -> tuple[str | None, str]:
    """Canonicalize only recognized hand dataset prefixes, never the publisher's suffix."""
    group = group.strip()
    prefix, sep, suffix = group.partition('_')
    prefix = prefix.strip().casefold()
    domain = _SOURCE_ALIASES.get(prefix, prefix)
    if feature not in ('hand_neutral', 'hand_veins') or domain not in ('crhd', 'ppr', 'ep'):
        return None, group
    if not sep or not suffix.strip():
        raise ValueError(f'Missing hand group identifier: {group!r}')
    return domain, domain + sep + suffix


def source_domain(*claims: str | None) -> str:
    domains = set()
    for claim in claims:
        if claim is None:
            continue
        if not isinstance(claim, str) or "::" in claim:
            raise ValueError(f"Invalid actual source: {claim!r}")
        domain = claim.strip().casefold()
        if domain in ("", "all", "unknown", "mixed", "none", "null", "n/a", "unspecified"):
            raise ValueError(f"Unresolved actual source: {claim!r}")
        domains.add(_SOURCE_ALIASES.get(domain, domain))
    if len(domains) != 1:
        raise ValueError(f"Missing or conflicting actual sources: {claims!r}")
    return domains.pop()


def group_counts(records: list[dict]) -> dict:
    return {f"val_{label}_groups": len({r["group"] for r in records if r.get("group") and r["is_positive"] is pos})
            for label, pos in (("positive", True), ("negative", False))}


def selection_binding(records: list[dict]) -> dict:
    # Keep the existing identity encoding. Bind group assignments separately.
    identities = [(r["source_id"], r["key"], r["is_positive"]) for r in records]
    grouped = [(*identity, r.get("group")) for identity, r in zip(identities, records)]
    return dict(selection_sha256=hashlib.sha256(json.dumps(sorted(identities)).encode()).hexdigest(),
                group_sha256=hashlib.sha256(json.dumps(sorted(grouped)).encode()).hexdigest())


def require_manifest(records: list[dict], sources: dict) -> Counter:
    """Compare with identities captured when traversing each original manifest."""
    by_directory = defaultdict(list)
    group_domains = {}
    for row in records:
        directory, sep, domain = row['source_id'].partition('::')
        if (not sep or directory != row['directory'] or source_domain(domain) != domain
                or group_domains.setdefault(row['group'], domain) != domain):
            raise ValueError('Unresolved or conflicting validation group source')
        by_directory[directory].append(row)
    if not records or by_directory.keys() != sources.keys():
        raise ValueError("Missing validation manifest")
    totals = Counter()
    for directory, manifest in sources.items():
        rows = by_directory[directory]
        counts = manifest["counts"]
        if (len(rows) != counts.get("val_pos", 0) + counts.get("val_neg", 0)
                or selection_binding(rows) != manifest["val_binding"]):
            raise ValueError(f"Changed validation membership or groups: {directory}")
        totals.update(counts)
    return totals


def require_full(metrics: dict, expected: dict) -> None:
    """Check a report against the independently frozen task, never its own available count."""
    sources = expected["evaluation_sources"]
    contract = metrics["metric_contract"]
    if (metrics["full_validation"] is not True or metrics["max_eval"] is not None
            or metrics["sampling"] != "full" or metrics["selected"] is not None
            or metrics["selection_sha256"] != expected["selection_sha256"]
            or metrics["group_sha256"] != expected["group_sha256"]
            or contract["native_size"] != expected["native_size"] or contract["in_ch"] != expected["in_ch"]
            or contract["act_thr"] != expected["act_thr_u8"] / 255.
            or not sources or metrics["by_source"].keys() != sources.keys()):
        raise ValueError("Cannot rank partial, unbound or changed validation")
    fields = ("val_pos", "val_neg", "val_positive_groups", "val_negative_groups")
    totals = Counter()
    for source, counts in sources.items():
        directory, sep, domain = source.partition("::")
        if not sep or directory not in expected["sources"] or source_domain(domain) != domain:
            raise ValueError(f"Unverified validation source: {source}")
        cur = metrics["by_source"][source]
        n = counts["val_pos"] + counts["val_neg"]
        required = {k: counts[k] for k in fields}
        required.update(val_n=n, available=n)
        if n <= 0 or any(type(cur.get(k)) is not int or cur[k] != v for k, v in required.items()):
            raise ValueError(f"Validation population mismatch: {source}")
        inactive = cur.get('val_inactive')
        if (type(inactive) is not int or not cur['val_neg'] <= inactive <= n
                or not inactive <= cur['inactive_pixels'] <= inactive * expected['native_size'] ** 2):
            raise ValueError(f'Invalid inactive image count: {source}')
        totals.update(required)
        totals['val_inactive'] += inactive
    if (type(metrics.get('val_inactive')) is not int or metrics['val_inactive'] != totals['val_inactive']
            or any(totals[k] != expected[k] for k in ("val_n", "val_pos", "val_neg"))
            or any(type(metrics.get(k)) is not int or metrics[k] != expected[k] for k in ("val_n", *fields))
            or type(metrics["val_available"]) is not int or metrics["val_available"] != totals["val_n"]):
        raise ValueError("Validation denominator mismatch")


def composite(metrics: dict) -> tuple[float | None, str | None]:
    if not metrics["val_active"]:
        return None, None
    formula = "mae_act_u8 + 6*(1-cos) + 3*abs(mag_ratio-1)"
    score = metrics["mae_act_u8"] + 6 * (1 - metrics["cos"]) + 3 * abs(metrics["mag_ratio"] - 1)
    if metrics["neg_fp_u8"] is not None:
        score += 2 * metrics["neg_fp_u8"]
        formula += " + 2*neg_fp_u8"
    return score, formula


def ranking_score(metrics: dict, expected: dict) -> float | None:
    require_full(metrics, expected)
    components = ("mae_act_u8", "cos", "mag_ratio", "neg_fp_u8")
    for scope in (metrics, *metrics["by_source"].values()):
        if (type(scope["val_active"]) is not int or not 0 < scope["val_active"] <= scope["val_pos"]
                or not scope["val_neg"] or scope["negative_acceptance_blocked"] is not False
                or not scope["val_positive_groups"] or not scope["val_negative_groups"]
                or any(type(scope.get(k)) not in (int, float) or not math.isfinite(scope[k]) for k in components)):
            return None
    score, formula = composite(metrics)
    if metrics["score_formula"] != formula or metrics["composite_score"] != score or not math.isfinite(score):
        raise ValueError("Validation score or formula mismatch")
    return score


@torch.inference_mode()
def evaluate_val(
    model: torch.nn.Module,
    device: torch.device,
    val_records: list[dict],
    native_size: int,
    in_ch: int,
    act_thr: float,
    max_eval: int | None = None,
    contact_out: Path | None = None,
    *,
    seed: int = 2026,
    expected: dict | None = None,
) -> dict[str, Any]:
    """Only an uncapped evaluation bound to an independent task can rank.

    Any explicit max_eval (including >= N) or missing task is diagnostic only.
    """
    if not val_records:
        raise ValueError("Validation requires a nonempty population")
    if native_size <= 0 or in_ch not in (3, 4) or not math.isfinite(act_thr) or act_thr <= 0:
        raise ValueError("expected a positive native_size and act_thr and 3 or 4 input channels")
    if max_eval is not None and (type(max_eval) is not int or max_eval <= 0):
        raise ValueError("max_eval must be a positive integer or None")
    records = []
    seen = set()
    for rec in val_records:
        source = rec.get("source_id")
        if type(source) not in (str, int) or not str(source).strip():
            raise ValueError("each validation record needs a source_id")
        source = str(source)
        directory, _, domain = source.rpartition("::")
        source_domain(domain, rec.get("dataset_id"))
        if rec.get("directory", directory) != directory or "::" in directory:
            raise ValueError(f"Conflicting validation directory: {source}")
        if not isinstance(rec.get("is_positive"), bool):
            raise ValueError("each validation record needs an explicit bool is_positive")
        if in_ch == 4 and not rec.get("mask"):
            raise ValueError("RGB+mask validation requires an explicit mask")
        if expected is not None and (not directory or not isinstance(rec.get("group"), str) or not rec["group"].strip()
                                     or rec.get("group_id", rec["group"]) != rec["group"]):
            raise ValueError("Bound validation requires an actual source and unambiguous group")
        if expected is not None:
            known, group = group_identity(expected['feature'], rec['group'])
            if group != rec['group'] or source_domain(domain, known) != domain:
                raise ValueError('Noncanonical group or inconsistent source in bound validation')
        key = str(rec["key"]) if "key" in rec else Path(rec["input"]).stem
        if not key.strip() or (source, key) in seen:
            raise ValueError(f"Empty or repeated validation identity: {source}/{key}")
        seen.add((source, key))
        records.append(dict(rec, source_id=source, key=key))
    records.sort(key=lambda r: (r["source_id"], r["key"], str(r["input"]), str(r["target"])))
    if expected is not None:
        require_manifest(records, expected["sources"])
    available = Counter(r["source_id"] for r in records)
    full = max_eval is None and expected is not None
    subset = records if max_eval is None else _stratified(records, min(max_eval, len(records)), seed, native_size, in_ch)
    by_source = defaultdict(list)
    rows = []
    contact = []
    was_training = model.training
    model.eval()
    try:
        for rec in subset:
            src, tgt, mask = _load_pair(rec, native_size, in_ch)
            inp = np.concatenate((src, mask[..., None]), axis=2) if in_ch == 4 else src
            tensor = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)
            output = model(tensor).float().cpu().numpy()
            if output.shape != tensor[:, :3].shape or not np.isfinite(output).all():
                raise ValueError(f"Invalid RGB output for {rec['key']}")
            raw = output[0].transpose(1, 2, 0)
            row = _measure(src, tgt, raw, mask, rec["is_positive"], act_thr)
            rows.append(row)
            by_source[rec["source_id"]].append(row)
            if contact_out is not None and len(contact) < 6:
                contact.append(_contact_row(rec["key"], src, np.clip(raw, 0, 1), tgt))
    finally:
        model.train(was_training)

    if contact:
        w, h = contact[0].size
        canvas = Image.new("RGB", (w, h * len(contact)))
        for index, image in enumerate(contact):
            canvas.paste(image, (0, index * h))
        contact_out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(contact_out, quality=92)

    members = defaultdict(list)
    for rec in subset:
        members[rec["source_id"]].append(rec)
    metrics = _grouped(rows)
    score, formula = composite(metrics)
    report = {
        **metrics, **group_counts(subset), **selection_binding(subset),
        "by_source": {
            source: {"available": count, **group_counts(members[source]), **_grouped(by_source[source])}
            for source, count in available.items()
        },
        "full_validation": full, "max_eval": max_eval,
        "val_available": len(records),
        "seed": seed,
        "sampling": ("full" if full else "uncapped_unverified" if max_eval is None else
                     "source, label, difficulty (fallback: median valid mean target edit)"),
        "selected": None if max_eval is None else [
            {k: r[k] for k in ("source_id", "key", "is_positive", "difficulty")} for r in subset
        ],
        "composite_score": score,
        "selection_score": None,
        "score_formula": formula,
        "target_thresholds": None,
        "metric_contract": {
            "native_size": native_size, "in_ch": in_ch, "act_thr": float(act_thr),
            "active": "is_positive and max(abs(target-input)) >= act_thr minus one float32 epsilon on valid pixels",
            "valid": "mask > 0 for RGB+mask, all pixels for RGB; inactive = valid minus active",
            "weak_positive": f"is_positive with <{_WEAK_PIXELS} active pixels",
            "units": "RGB255 after clipping; zero_mask_max is raw max abs(output-input) on zero mask in RGB01",
            "aggregation": "equal images with observations, global max for zero_mask_max; empty = null",
            "cos_mag_ratio": "active RGB deltas; zero prediction has cosine 0",
            "edits": "abs(prediction-input); neg_fp_u8 is full-frame; inactive P99 uses pixel channel max",
            "baseline": "input vs target; all includes zero-mask pixels",
        },
    }
    if full:
        report["selection_score"] = ranking_score(report, expected)
    return report
